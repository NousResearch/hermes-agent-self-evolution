//! Offline prerequisite timing screen; no authority to remove instructions.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::error::{InstrumentsError, Result};
use crate::value::{
    as_object, checked_add_i128, checked_mul_i128, exact_u64, field, has_content, invalid,
    json_int, keys_equal,
};

/// Validate a nonempty textual label.
fn label(value: &Value) -> Result<String> {
    let Some(text) = value.as_str() else {
        return invalid("expected a nonempty label");
    };
    if !has_content(text) {
        return invalid("expected a nonempty label");
    }
    Ok(text.to_owned())
}

/// Validate an exact nonnegative token or batch count with a minimum.
fn count(value: &Value, minimum: u64) -> Result<u64> {
    let count = exact_u64(value, "invalid token or batch count")?;
    if count < minimum {
        return invalid("invalid token or batch count");
    }
    Ok(count)
}

/// Read an optional integer timing field.
fn optional_count(value: &Value, minimum: u64) -> Result<Option<u64>> {
    if value.is_null() {
        Ok(None)
    } else {
        count(value, minimum).map(Some)
    }
}

/// Return true when a JSON value compares equal to zero in the reference.
fn compares_zero(value: &Value) -> bool {
    match value {
        Value::Bool(flag) => !*flag,
        Value::Number(number) => number.as_f64() == Some(0.0),
        _ => false,
    }
}

/// Running totals and validation state across panel cases.
struct Running {
    /// Distinct case identifiers.
    seen_ids: BTreeSet<String>,
    /// Baseline token total.
    total: i128,
    /// Initial context token total.
    initial_total: i128,
    /// Extra delivery token total.
    extra: i128,
    /// Observed prerequisite decisions.
    observed: i128,
    /// Late prerequisite decisions.
    late: i128,
    /// Families with at least one late decision.
    missed: BTreeSet<String>,
}

impl Running {
    /// Create zeroed running totals.
    fn new() -> Self {
        Self {
            seen_ids: BTreeSet::new(),
            total: 0,
            initial_total: 0,
            extra: 0,
            observed: 0,
            late: 0,
            missed: BTreeSet::new(),
        }
    }
}

/// Validate and parse the distinct required prerequisite names.
fn required_names(required: &Value) -> Result<Vec<String>> {
    let message = "expected distinct prerequisite names";
    let Some(items) = required.as_array() else {
        return invalid(message);
    };
    if items.is_empty() {
        return invalid(message);
    }
    let mut names = Vec::with_capacity(items.len());
    for item in items {
        names.push(label(item)?);
    }
    let unique: BTreeSet<&String> = names.iter().collect();
    if unique.len() != names.len() {
        return invalid(message);
    }
    Ok(names)
}

/// Validate one prerequisite timing entry and update late/observed counters.
fn check_timing(
    timing: &Value,
    initial: u64,
    batches: &BTreeSet<u64>,
    family: &str,
    running: &mut Running,
) -> Result<()> {
    let timing = as_object(timing, "incomplete prerequisite inventory")?;
    let ready_value = timing
        .get("ready")
        .ok_or_else(|| InstrumentsError::Value("incomplete prerequisite inventory".to_owned()))?;
    let first_value = timing
        .get("first")
        .ok_or_else(|| InstrumentsError::Value("incomplete prerequisite inventory".to_owned()))?;
    if compares_zero(ready_value) && initial == 0 {
        return invalid("initial rule without initial context");
    }
    let ready = optional_count(ready_value, 0)?;
    if let Some(ready_batch) = ready
        && ready_batch > 0
        && !batches.contains(&ready_batch)
    {
        return invalid("missing delivery receipt for batch");
    }
    if let Some(first_decision) = optional_count(first_value, 1)? {
        running.observed = checked_add_i128(running.observed, 1)?;
        if ready.is_none_or(|ready_batch| ready_batch >= first_decision) {
            running.late = checked_add_i128(running.late, 1)?;
            running.missed.insert(family.to_owned());
        }
    }
    Ok(())
}

/// Validate one case row and update all running totals.
fn process_case(
    case_value: &Value,
    model: &str,
    provider: &str,
    required: &[String],
    running: &mut Running,
) -> Result<()> {
    let case = as_object(case_value, "mismatched route")?;
    if case.get("model").and_then(Value::as_str) != Some(model)
        || case.get("provider").and_then(Value::as_str) != Some(provider)
    {
        return invalid("mismatched route");
    }
    let family = label(field(case, "family", "expected a nonempty label")?)?;
    let case_id = label(field(case, "id", "expected a nonempty label")?)?;
    if !running.seen_ids.insert(case_id) {
        return invalid("duplicate case");
    }
    let rules_value = field(case, "rules", "incomplete prerequisite inventory")?;
    let Some(rules) = rules_value.as_object() else {
        return invalid("incomplete prerequisite inventory");
    };
    let required_refs: Vec<&str> = required.iter().map(String::as_str).collect();
    if !keys_equal(rules, &required_refs) {
        return invalid("incomplete prerequisite inventory");
    }
    let deliveries = field(case, "deliveries", "expected delivery receipts")?
        .as_array()
        .ok_or_else(|| InstrumentsError::Value("expected delivery receipts".to_owned()))?;
    let baseline = count(case.get("baseline").unwrap_or(&Value::Null), 1)?;
    let initial = count(case.get("initial").unwrap_or(&Value::Null), 0)?;
    running.total = checked_add_i128(running.total, i128::from(baseline))?;
    running.initial_total = checked_add_i128(running.initial_total, i128::from(initial))?;
    let mut batches: BTreeSet<u64> = BTreeSet::new();
    for delivery_value in deliveries {
        let delivery = as_object(delivery_value, "invalid token or batch count")?;
        let batch = count(delivery.get("batch").unwrap_or(&Value::Null), 1)?;
        let tokens = count(delivery.get("tokens").unwrap_or(&Value::Null), 1)?;
        batches.insert(batch);
        running.extra = checked_add_i128(running.extra, i128::from(tokens))?;
    }
    for rule in required {
        let timing = rules.get(rule).ok_or_else(|| {
            InstrumentsError::Value("incomplete prerequisite inventory".to_owned())
        })?;
        check_timing(timing, initial, &batches, &family, running)?;
    }
    Ok(())
}

/// Build the screen decision and result object from running totals.
fn result_from_totals(case_count: usize, percent: u64, running: &Running) -> Result<Value> {
    let saved = running
        .total
        .checked_sub(running.initial_total)
        .and_then(|value| value.checked_sub(running.extra))
        .ok_or_else(|| InstrumentsError::Value("integer overflow".to_owned()))?;
    let saved_scaled = checked_mul_i128(saved, 100)?;
    let threshold = checked_mul_i128(i128::from(percent), running.total)?;
    let ok = running.observed > 0 && running.late == 0 && saved_scaled >= threshold;
    let mut result = Map::new();
    result.insert(
        "decision".to_owned(),
        Value::String(if ok { "screen_only" } else { "hold" }.to_owned()),
    );
    result.insert(
        "cases".to_owned(),
        json_int(i128::try_from(case_count).unwrap_or(i128::MAX))?,
    );
    result.insert("baseline".to_owned(), json_int(running.total)?);
    result.insert("initial".to_owned(), json_int(running.initial_total)?);
    result.insert("extra".to_owned(), json_int(running.extra)?);
    result.insert("saved".to_owned(), json_int(saved)?);
    result.insert("observed".to_owned(), json_int(running.observed)?);
    result.insert("late".to_owned(), json_int(running.late)?);
    result.insert(
        "missed_families".to_owned(),
        json_int(i128::try_from(running.missed.len()).unwrap_or(i128::MAX))?,
    );
    Ok(Value::Object(result))
}

/// Check prerequisite delivery timing before tool batches.
pub fn screen(
    model: &str,
    provider: &str,
    minimum_percent: &Value,
    required: &Value,
    cases: &Value,
) -> Result<Value> {
    if !has_content(model) || !has_content(provider) {
        return invalid("expected a nonempty label");
    }
    let percent = count(minimum_percent, 1)?;
    if percent > 100 {
        return invalid("minimum_percent must be in 1..100");
    }
    let required = required_names(required)?;
    let Some(case_items) = cases.as_array() else {
        return invalid("expected cases");
    };
    if case_items.is_empty() {
        return invalid("expected cases");
    }
    let mut running = Running::new();
    for case_value in case_items {
        process_case(case_value, model, provider, &required, &mut running)?;
    }
    result_from_totals(case_items.len(), percent, &running)
}

/// Screen a panel object using the reference keyword names.
pub fn screen_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let model = object
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let provider = object
        .get("provider")
        .and_then(Value::as_str)
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let minimum_percent = field(object, "minimum_percent", missing)?;
    let required = field(object, "required", missing)?;
    let cases = field(object, "cases", missing)?;
    screen(model, provider, minimum_percent, required, cases)
}
