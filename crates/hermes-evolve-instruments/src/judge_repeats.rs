//! Offline repeat audit for one matched judge comparison, not a promotion gate.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use serde_json::{Map, Number, Value};

use crate::error::{InstrumentsError, Result};
use crate::rational::Ratio;
use crate::value::{
    as_array, as_object, exact_u64, has_content, invalid, is_digest_str, json_usize,
};

/// Return the winner label for one margin.
fn winner(margin: Ratio) -> Result<Option<&'static str>> {
    match margin.compare(Ratio::zero())? {
        Ordering::Greater => Ok(Some("left")),
        Ordering::Less => Ok(Some("right")),
        Ordering::Equal => Ok(None),
    }
}

/// Convert an optional winner into a JSON string or null.
fn winner_value(label: Option<&'static str>) -> Value {
    label.map_or(Value::Null, |text| Value::String(text.to_owned()))
}

/// Validate a score in [0, 1] and return its exact rational value.
fn score_ratio(value: Option<&Value>) -> Result<Ratio> {
    let Some(Value::Number(number)) = value else {
        return invalid("invalid score");
    };
    let Some(float) = number.as_f64() else {
        return invalid("invalid score");
    };
    if !float.is_finite() || !(0.0..=1.0).contains(&float) {
        return invalid("invalid score");
    }
    Ratio::from_json_number(number)
}

/// Return a receipt cost as an exact rational number.
fn row_cost(row: &Map<String, Value>) -> Result<Ratio> {
    let number = row
        .get("cost")
        .and_then(Value::as_number)
        .ok_or_else(|| InstrumentsError::Value("invalid reported cost".to_owned()))?;
    Ratio::from_json_number(number)
}

/// Check the finish list equals exactly one `stop` marker.
fn finish_is_stop(row: &Map<String, Value>) -> bool {
    let Some(Value::Array(items)) = row.get("finish") else {
        return false;
    };
    items.len() == 1 && items.first().and_then(Value::as_str) == Some("stop")
}

/// Validate the two distinct frozen request hashes.
fn parse_wires(wires: &Value) -> Result<Vec<String>> {
    let message = "expected two distinct frozen request hashes";
    let wire_list = as_array(wires, message)?;
    if wire_list.len() != 2 {
        return invalid(message);
    }
    let mut values = Vec::with_capacity(2);
    for wire in wire_list {
        let Some(text) = wire.as_str() else {
            return invalid(message);
        };
        if !is_digest_str(text) {
            return invalid(message);
        }
        values.push(text.to_owned());
    }
    if values.first() == values.last() {
        return invalid(message);
    }
    Ok(values)
}

/// Validate the positive margin threshold and return its exact value.
fn parse_threshold(threshold: &Value) -> Result<Ratio> {
    let message = "expected a positive margin threshold up to one";
    let Value::Number(number) = threshold else {
        return invalid(message);
    };
    let Some(float) = number.as_f64() else {
        return invalid(message);
    };
    if !float.is_finite() || float <= 0.0 || float > 1.0 {
        return invalid(message);
    }
    Ratio::from_json_number(number)
}

/// Validate pair rows and return exact per-round score margins.
fn pair_margins(pair_list: &[Value], provider: &str, wire_values: &[String]) -> Result<Vec<Ratio>> {
    let mut seen_ids = BTreeSet::new();
    let mut margins = Vec::with_capacity(pair_list.len());
    for pair in pair_list {
        let pair_array = as_array(pair, "expected one left/right pair per round")?;
        if pair_array.len() != 2 {
            return invalid("expected one left/right pair per round");
        }
        let mut scores = Vec::with_capacity(2);
        for (row_value, wire) in pair_array.iter().zip(wire_values) {
            let row = as_object(row_value, "mismatched or incomplete judge request")?;
            let provider_matches = row.get("provider").and_then(Value::as_str) == Some(provider);
            let wire_matches = row.get("wire").and_then(Value::as_str) == Some(wire.as_str());
            if !provider_matches || !wire_matches || !finish_is_stop(row) {
                return invalid("mismatched or incomplete judge request");
            }
            let Some(request_id) = row.get("request_id").and_then(Value::as_str) else {
                return invalid("missing or duplicate request ID");
            };
            if !has_content(request_id) || !seen_ids.insert(request_id.to_owned()) {
                return invalid("missing or duplicate request ID");
            }
            scores.push(score_ratio(row.get("score"))?);
        }
        let Some(first) = scores.first() else {
            return invalid("expected one left/right pair per round");
        };
        let Some(second) = scores.get(1) else {
            return invalid("expected one left/right pair per round");
        };
        margins.push((*first).sub(*second)?);
    }
    Ok(margins)
}

/// Replay stopping once the absolute cumulative mean reaches the threshold.
fn replay(
    margins: &[Ratio],
    pair_list: &[Value],
    threshold: &Ratio,
) -> Result<(Ratio, Ratio, usize)> {
    let mut total = Ratio::zero();
    let mut cost = Ratio::zero();
    let mut used = 1_usize;
    for (index, (margin, pair_value)) in margins.iter().zip(pair_list).enumerate() {
        total = total.add(*margin)?;
        let pair_array = as_array(pair_value, "expected one left/right pair per round")?;
        for row_value in pair_array {
            let row = as_object(row_value, "mismatched or incomplete judge request")?;
            cost = cost.add(row_cost(row)?)?;
        }
        used = index.saturating_add(1);
        let used_ratio = Ratio::from_int(i128::try_from(used).unwrap_or(i128::MAX));
        let scaled = (*threshold).mul(used_ratio)?;
        if total.abs()?.compare(scaled)? != Ordering::Less {
            return Ok((total, cost, used));
        }
    }
    Ok((total, cost, used))
}

/// Convert an exact rational value into a finite JSON number.
fn ratio_value(value: Ratio) -> Result<Value> {
    let float = value.to_f64()?;
    Number::from_f64(float)
        .map(Value::Number)
        .ok_or_else(|| InstrumentsError::Value("invalid decimal result".to_owned()))
}

/// Audit one matched repeated-judge comparison against frozen request hashes.
pub fn compare(
    model: &str,
    provider: &str,
    wires: &Value,
    rounds: &Value,
    threshold: &Value,
    pairs: &Value,
) -> Result<Value> {
    if !has_content(provider) {
        return invalid("expected provider");
    }
    let wire_values = parse_wires(wires)?;
    let threshold_ratio = parse_threshold(threshold)?;
    let round_count = exact_u64(rounds, "incomplete repeat panel")?;
    if round_count < 2 {
        return invalid("incomplete repeat panel");
    }
    let pair_list = as_array(pairs, "incomplete repeat panel")?;
    if u64::try_from(pair_list.len()).unwrap_or(u64::MAX) != round_count {
        return invalid("incomplete repeat panel");
    }

    let mut attempts = Map::new();
    for (index, pair) in pair_list.iter().enumerate() {
        attempts.insert(index.to_string(), pair.clone());
    }
    let billed_summary =
        hermes_evolve_stats::economics::summarize(model, &Value::Object(attempts), &[])?;
    let billed = serde_json::to_value(billed_summary)
        .map_err(|error| InstrumentsError::Value(error.to_string()))?;

    let margins = pair_margins(pair_list, provider, &wire_values)?;
    let mut all_margin = Ratio::zero();
    for margin in &margins {
        all_margin = all_margin.add(*margin)?;
    }
    let (total, cost, used) = replay(&margins, pair_list, &threshold_ratio)?;
    let first_winner = winner(margins.first().copied().unwrap_or_else(Ratio::zero))?;
    let mut winners = Vec::with_capacity(margins.len());
    for margin in &margins {
        winners.push(winner(*margin)?);
    }
    let unanimous = if winners.iter().all(|label| *label == first_winner) {
        first_winner
    } else {
        None
    };
    let mut margin_values = Vec::with_capacity(margins.len());
    for margin in &margins {
        margin_values.push(ratio_value(*margin)?);
    }

    let mut result = Map::new();
    result.insert("first".to_owned(), winner_value(first_winner));
    result.insert("all".to_owned(), winner_value(winner(all_margin)?));
    result.insert("unanimous".to_owned(), winner_value(unanimous));
    result.insert("adaptive".to_owned(), winner_value(winner(total)?));
    result.insert("used".to_owned(), json_usize(used)?);
    result.insert("replay_cost".to_owned(), ratio_value(cost)?);
    result.insert("margins".to_owned(), Value::Array(margin_values));
    result.insert("billed".to_owned(), billed);
    Ok(Value::Object(result))
}

/// Audit a repeated-judge panel supplied as a JSON object.
pub fn compare_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "incomplete repeat panel")?;
    let missing = "incomplete repeat panel";
    let model = object
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let provider = object
        .get("provider")
        .and_then(Value::as_str)
        .ok_or_else(|| InstrumentsError::Value("expected provider".to_owned()))?;
    let wires = object
        .get("wires")
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let rounds = object
        .get("rounds")
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let threshold = object
        .get("threshold")
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let pairs = object
        .get("pairs")
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    compare(model, provider, wires, rounds, threshold, pairs)
}
