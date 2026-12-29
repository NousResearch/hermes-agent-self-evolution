//! Compare matched single responses, not autonomous trajectories.

use std::collections::BTreeSet;

use serde_json::{Map, Number, Value};

use crate::error::{InstrumentsError, Result};
use crate::rational::Ratio;
use crate::value::{
    as_array, as_object, checked_add_i128, exact_u64, field, has_content, invalid, json_int,
    keys_equal, require_digest,
};

/// One validated control and variant receipt pair.
type ReceiptPair<'a> = (&'a Map<String, Value>, &'a Map<String, Value>);

/// Validate one paired receipt row and return its object view.
fn validate_row<'a>(
    row: &'a Value,
    provider: &str,
    seen: &mut BTreeSet<String>,
) -> Result<&'a Map<String, Value>> {
    let object = as_object(row, "mismatched provider")?;
    if object.get("provider").and_then(Value::as_str) != Some(provider) {
        return invalid("mismatched provider");
    }
    for key in ["wire", "masked", "body", "gold_hash", "answer_hash"] {
        let value = field(object, key, "invalid SHA-256 commitment")?;
        require_digest(value, "invalid SHA-256 commitment")?;
    }
    let Some(wire) = object.get("wire").and_then(Value::as_str) else {
        return invalid("invalid SHA-256 commitment");
    };
    if !seen.insert(wire.to_owned()) {
        return invalid("duplicate request; analyze repeats separately");
    }
    let choice_message = "expected one recorded choice";
    let indices = field(object, "indices", choice_message)?;
    let Some(indices) = indices.as_array() else {
        return invalid(choice_message);
    };
    let zero = indices.len() == 1
        && matches!(
            indices.first(),
            Some(Value::Number(number))
                if number.as_u64() == Some(0) || number.as_i64() == Some(0)
        );
    if !zero {
        return invalid(choice_message);
    }
    let tools = field(object, "tools_requested", choice_message)?;
    if !matches!(tools, Value::Bool(_)) {
        return invalid(choice_message);
    }
    let finish = field(object, "finish", choice_message)?;
    if finish.as_array().is_none_or(std::vec::Vec::is_empty) {
        return invalid(choice_message);
    }
    let prompt = field(object, "prompt", "invalid cache accounting")?;
    if exact_u64(prompt, "invalid cache accounting")? == 0 {
        return invalid("invalid cache accounting");
    }
    let cache = object.get("cache");
    let Some(Value::Object(cache)) = cache else {
        return invalid("invalid cache accounting");
    };
    if !cache.contains_key("cached_tokens") || !cache.contains_key("cache_write_tokens") {
        return invalid("invalid cache accounting");
    }
    Ok(object)
}

/// Return true when the finish list is a nonempty set containing only `stop`.
fn finish_is_stop(object: &Map<String, Value>) -> Result<bool> {
    let Some(Value::Array(items)) = object.get("finish") else {
        return Ok(false);
    };
    let mut all_stop = true;
    for item in items {
        match item {
            Value::String(text) if text == "stop" => {}
            Value::Array(_) | Value::Object(_) => {
                return invalid("unhashable type");
            }
            _ => all_stop = false,
        }
    }
    Ok(all_stop && !items.is_empty())
}

/// Build the arms summary value for one side of the paired panel.
fn summarize_arm(model: &str, pairs: &[ReceiptPair<'_>], arm: usize) -> Result<Value> {
    let mut attempts = Map::new();
    let mut verified = Vec::new();
    for (index, (control, variant)) in pairs.iter().enumerate() {
        let row = if arm == 0 { *control } else { *variant };
        let key = index.to_string();
        attempts.insert(key.clone(), Value::Array(vec![Value::Object(row.clone())]));
        let answer = row.get("answer_hash").and_then(Value::as_str);
        let gold = row.get("gold_hash").and_then(Value::as_str);
        let tools_requested = row
            .get("tools_requested")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if answer == gold && finish_is_stop(row)? && !tools_requested {
            verified.push(key);
        }
    }
    let summary =
        hermes_evolve_stats::economics::summarize(model, &Value::Object(attempts), &verified)?;
    serde_json::to_value(summary).map_err(|error| InstrumentsError::Value(error.to_string()))
}

/// Return a receipt cost as an exact rational number.
fn receipt_cost(object: &Map<String, Value>) -> Result<Ratio> {
    let number = object
        .get("cost")
        .and_then(Value::as_number)
        .ok_or_else(|| InstrumentsError::Value("invalid reported cost".to_owned()))?;
    Ratio::from_json_number(number)
}

/// Compare matched single responses across a paired prompt panel.
pub fn compare(model: &str, provider: &str, pairs: &Value) -> Result<Value> {
    let message = "expected one provider and nonempty pairs";
    if !has_content(provider) {
        return invalid(message);
    }
    let pair_list = as_array(pairs, message)?;
    if pair_list.is_empty() {
        return invalid(message);
    }
    let mut seen = BTreeSet::new();
    let mut parsed: Vec<ReceiptPair<'_>> = Vec::new();
    for pair in pair_list {
        let pair_object = as_object(pair, "expected control and variant")?;
        if !keys_equal(pair_object, &["control", "variant"]) {
            return invalid("expected control and variant");
        }
        let control = field(pair_object, "control", "expected control and variant")?;
        let variant = field(pair_object, "variant", "expected control and variant")?;
        let control = validate_row(control, provider, &mut seen)?;
        let variant = validate_row(variant, provider, &mut seen)?;
        for key in ["masked", "body", "gold_hash"] {
            if control.get(key) != variant.get(key) {
                return invalid("unmatched request, source result or grading target");
            }
        }
        parsed.push((control, variant));
    }
    let control_summary = summarize_arm(model, &parsed, 0)?;
    let variant_summary = summarize_arm(model, &parsed, 1)?;

    let mut minimum_saved: Option<i128> = None;
    let mut prompt_saved = 0_i128;
    for (control, variant) in &parsed {
        let left = exact_u64(
            control.get("prompt").unwrap_or(&Value::Null),
            "invalid cache accounting",
        )?;
        let right = exact_u64(
            variant.get("prompt").unwrap_or(&Value::Null),
            "invalid cache accounting",
        )?;
        let difference = i128::from(left) - i128::from(right);
        minimum_saved = Some(match minimum_saved {
            Some(current) => current.min(difference),
            None => difference,
        });
        prompt_saved = checked_add_i128(prompt_saved, difference)?;
    }
    let mut delta = Ratio::zero();
    for (control, variant) in &parsed {
        delta = delta.add(receipt_cost(variant)?.sub(receipt_cost(control)?)?)?;
    }
    let verified_control = control_summary
        .get("verified")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let verified_variant = variant_summary
        .get("verified")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let expected = u64::try_from(parsed.len()).unwrap_or(u64::MAX);
    let minimum = minimum_saved.unwrap_or(0);
    let accepted = minimum > 0 && verified_control == expected && verified_variant == expected;
    let observed_delta = delta.to_f64()?;
    let delta_value = Number::from_f64(observed_delta)
        .map(Value::Number)
        .ok_or_else(|| InstrumentsError::Value("invalid decimal result".to_owned()))?;
    let mut result = Map::new();
    result.insert("control".to_owned(), control_summary);
    result.insert("variant".to_owned(), variant_summary);
    result.insert("prompt_saved".to_owned(), json_int(prompt_saved)?);
    result.insert("observed_cost_delta".to_owned(), delta_value);
    result.insert(
        "decision".to_owned(),
        Value::String(if accepted { "prompt_only" } else { "hold" }.to_owned()),
    );
    Ok(Value::Object(result))
}

/// Compare one paired request panel supplied as a JSON object.
pub fn compare_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected one provider and nonempty pairs")?;
    let missing = "expected one provider and nonempty pairs";
    let model = object
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| InstrumentsError::Value("expected one model".to_owned()))?;
    let provider = object
        .get("provider")
        .and_then(Value::as_str)
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let pairs = object
        .get("pairs")
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    compare(model, provider, pairs)
}
