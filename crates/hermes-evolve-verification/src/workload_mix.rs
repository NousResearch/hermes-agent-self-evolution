//! Scenario sensitivity for paired costs under a target workload mix.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use serde_json::{Map, Value, json};

use crate::decimal::Decimal;
use crate::economics::summarize;
use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, strict_i64};
use crate::util::{finite_f64_value, rational_to_f64};

type Block = [BigRational; 5];

/// Screening options for paired workload costs.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScreenOptions {
    /// Required saving in integer percentage points from 0 to 100.
    pub min_saving_pct: i64,
    /// Require matching decision commitments on exposed arms.
    pub require_matched_decisions: bool,
    /// Optional inclusive tolerance for first-exposure cache-count drift.
    pub max_cache_delta_tokens: Option<i64>,
}

fn zero_block() -> Block {
    [
        BigRational::zero(),
        BigRational::zero(),
        BigRational::zero(),
        BigRational::zero(),
        BigRational::zero(),
    ]
}

fn rat_int(value: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn cost_rational(row: &Value) -> Result<BigRational> {
    let Some(cost) = row.get("cost") else {
        return Err(VerificationError::Value("invalid reported cost".to_owned()));
    };
    if let Some(number) = cost.as_number() {
        if let Some(unsigned) = number.as_u64() {
            return Ok(BigRational::from_integer(BigInt::from(unsigned)));
        }
        if let Some(signed) = number.as_i64() {
            return Ok(BigRational::from_integer(BigInt::from(signed)));
        }
    }
    let Some(decimal) = Decimal::from_value(cost) else {
        return Err(VerificationError::Value("invalid reported cost".to_owned()));
    };
    if decimal.is_negative() {
        return Err(VerificationError::Value("invalid reported cost".to_owned()));
    }
    decimal
        .to_rational()
        .ok_or_else(|| VerificationError::Value("invalid reported cost".to_owned()))
}

fn check_decimal_costs(rows: &[Value]) -> Result<()> {
    for row in rows {
        let Some(cost) = row.get("cost") else {
            continue;
        };
        let is_float = cost
            .as_number()
            .is_some_and(|number| !number.is_i64() && !number.is_u64())
            || crate::json::decimal_lexeme(cost).is_some();
        if is_float {
            let Some(decimal) = Decimal::from_value(cost) else {
                return Err(VerificationError::Value("invalid decimal cost".to_owned()));
            };
            if decimal.is_negative() || !decimal.within_precision() {
                return Err(VerificationError::Value("invalid decimal cost".to_owned()));
            }
        }
    }
    Ok(())
}

/// Approximate a decimal cost as a finite metering float.
///
/// The summary is used only for route and receipt validation; exact costs are
/// read separately. Very large coefficients can overflow both numerator and
/// denominator even when the value itself is near one, so a non-finite lossy
/// conversion falls back to the value's base-ten magnitude.
fn meter_float(decimal: &Decimal) -> f64 {
    let lossy = decimal.to_f64_lossy();
    if lossy.is_finite() {
        return lossy;
    }
    let adjusted = decimal.adjusted();
    if adjusted > 308 {
        return f64::INFINITY;
    }
    if adjusted < -323 {
        return 0.0;
    }
    let exponent = i32::try_from(adjusted).unwrap_or(0);
    10_f64.powi(exponent)
}

fn rows_for_summary(rows: &[Value]) -> Result<Value> {
    let mut output = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(object) = row.as_object() else {
            return Err(VerificationError::Value(
                "expected request objects".to_owned(),
            ));
        };
        let cost = object.get("cost");
        let convert = cost.is_some_and(|value| {
            crate::json::decimal_lexeme(value).is_some()
                || value
                    .as_number()
                    .is_some_and(|number| !number.is_i64() && !number.is_u64())
        });
        if convert && let Some(cost) = cost {
            let Some(decimal) = Decimal::from_value(cost) else {
                return Err(VerificationError::Value("invalid reported cost".to_owned()));
            };
            let float = meter_float(&decimal);
            if !float.is_finite() {
                return Err(VerificationError::Value("invalid reported cost".to_owned()));
            }
            let mut clone = object.clone();
            let Some(number) = serde_json::Number::from_f64(float) else {
                return Err(VerificationError::Value("invalid reported cost".to_owned()));
            };
            clone.insert("cost".to_owned(), Value::Number(number));
            output.push(Value::Object(clone));
        } else {
            output.push(row.clone());
        }
    }
    Ok(Value::Array(output))
}

fn measure_arm(
    model: &str,
    provider: &str,
    arm: &Value,
    receipts: &mut BTreeSet<String>,
) -> Result<(BigRational, bool)> {
    let Some(object) = arm.as_object() else {
        return Err(VerificationError::Value(
            "expected a boolean verdict and request receipts".to_owned(),
        ));
    };
    let keys_ok =
        object.len() == 2 && object.contains_key("verified") && object.contains_key("receipts");
    let Some(Value::Bool(verified)) = object.get("verified") else {
        return Err(VerificationError::Value(
            "expected a boolean verdict and request receipts".to_owned(),
        ));
    };
    if !keys_ok {
        return Err(VerificationError::Value(
            "expected a boolean verdict and request receipts".to_owned(),
        ));
    }
    let Some(rows) = object.get("receipts").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "expected request objects".to_owned(),
        ));
    };
    if !rows.iter().all(Value::is_object) {
        return Err(VerificationError::Value(
            "expected request objects".to_owned(),
        ));
    }
    check_decimal_costs(rows)?;
    let mut attempts = Map::new();
    attempts.insert("attempt".to_owned(), rows_for_summary(rows)?);
    summarize(model, &Value::Object(attempts), &[])?;
    for row in rows {
        if row.get("provider").and_then(Value::as_str) != Some(provider) {
            return Err(VerificationError::Value("provider mismatch".to_owned()));
        }
    }
    for row in rows {
        let Some(key) = row.get("id").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "expected unique receipt IDs across both arms".to_owned(),
            ));
        };
        if key.trim().is_empty() || !receipts.insert(key.to_owned()) {
            return Err(VerificationError::Value(
                "expected unique receipt IDs across both arms".to_owned(),
            ));
        }
    }
    let mut total = BigRational::zero();
    for row in rows {
        total += cost_rational(row)?;
    }
    Ok((total, *verified))
}

fn saving(
    totals: &BTreeMap<String, Block>,
    weights: &BTreeMap<String, i64>,
    removed: Option<&BTreeMap<String, Block>>,
) -> Option<(BigRational, BigRational)> {
    let mut values = [
        BigRational::zero(),
        BigRational::zero(),
        BigRational::zero(),
        BigRational::zero(),
    ];
    for (key, weight) in weights {
        let original = totals.get(key)?;
        let mut block = original.clone();
        if let Some(removed) = removed
            && let Some(extra) = removed.get(key)
        {
            for index in 0..5 {
                block[index] -= extra[index].clone();
            }
        }
        if block[0].is_zero() {
            return None;
        }
        let factor = rat_int(*weight) / block[0].clone();
        for index in 0..4 {
            values[index] += factor.clone() * block[index + 1].clone();
        }
    }
    let [spend, successes, other, verified] = values;
    if successes.is_zero() || verified.is_zero() {
        return None;
    }
    let baseline = spend / successes;
    let saving = baseline.clone() - other / verified;
    Some((saving, baseline))
}

#[allow(clippy::float_cmp)]
fn reported_saving(result: Option<&(BigRational, BigRational)>) -> Result<Value> {
    let Some((saving, _)) = result else {
        return Ok(Value::Null);
    };
    let underflow =
        || VerificationError::Value("saving would underflow to zero in the report".to_owned());
    let amount = match rational_to_f64(saving) {
        Ok(amount) => amount,
        Err(_) if saving.abs() < rat_int(1) => return Err(underflow()),
        Err(error) => return Err(error),
    };
    if amount == 0.0 && !saving.is_zero() {
        return Err(underflow());
    }
    finite_f64_value(amount)
}

fn misses(result: Option<&(BigRational, BigRational)>, floor: i64) -> bool {
    let Some((saving, baseline)) = result else {
        return true;
    };
    saving.is_negative()
        || saving.is_zero()
        || saving.clone() * rat_int(100) < rat_int(floor) * baseline.clone()
}

fn pair_labels(object: &Map<String, Value>) -> Result<(&str, &str, &str)> {
    let keys_ok = object.len() == 5
        && ["id", "family", "stratum", "control", "variant"]
            .iter()
            .all(|key| object.contains_key(*key));
    if !keys_ok {
        return Err(VerificationError::Value(
            "unexpected pair fields".to_owned(),
        ));
    }
    let label_error =
        || VerificationError::Value("expected nonempty labels and unique pair IDs".to_owned());
    let Some(key) = object.get("id").and_then(Value::as_str) else {
        return Err(label_error());
    };
    let Some(family) = object.get("family").and_then(Value::as_str) else {
        return Err(label_error());
    };
    let Some(group) = object.get("stratum").and_then(Value::as_str) else {
        return Err(label_error());
    };
    Ok((key, family, group))
}

fn evaluate(
    model: &str,
    provider: &str,
    pairs: &[Value],
    weights: &BTreeMap<String, i64>,
    floor: i64,
) -> Result<Value> {
    let mut seen = BTreeSet::new();
    let mut receipts = BTreeSet::new();
    let mut lost = Vec::new();
    let mut totals: BTreeMap<String, Block> = BTreeMap::new();
    let mut families: BTreeMap<String, BTreeMap<String, Block>> = BTreeMap::new();
    let mut observed: BTreeMap<String, i64> = BTreeMap::new();
    for row in pairs {
        let unexpected = || VerificationError::Value("unexpected pair fields".to_owned());
        let Some(object) = row.as_object() else {
            return Err(unexpected());
        };
        let (key, family, group) = pair_labels(object)?;
        if key.trim().is_empty()
            || family.trim().is_empty()
            || group.trim().is_empty()
            || !seen.insert(key.to_owned())
        {
            return Err(VerificationError::Value(
                "expected nonempty labels and unique pair IDs".to_owned(),
            ));
        }
        let control_arm = object.get("control").cloned().unwrap_or(Value::Null);
        let variant_arm = object.get("variant").cloned().unwrap_or(Value::Null);
        let left = measure_arm(model, provider, &control_arm, &mut receipts)?;
        let right = measure_arm(model, provider, &variant_arm, &mut receipts)?;
        if left.1 && !right.1 {
            lost.push(key.to_owned());
        }
        *observed.entry(group.to_owned()).or_insert(0) += 1;
        let totals_block = totals.entry(group.to_owned()).or_insert_with(zero_block);
        accumulate(totals_block, &left, &right);
        let family_block = families
            .entry(family.to_owned())
            .or_default()
            .entry(group.to_owned())
            .or_insert_with(zero_block);
        accumulate(family_block, &left, &right);
    }
    let strata_match =
        totals.len() == weights.len() && totals.keys().all(|key| weights.contains_key(key));
    if !strata_match {
        return Err(VerificationError::Value(
            "target and measured strata must match".to_owned(),
        ));
    }
    let weighted = saving(&totals, weights, None);
    let actual = saving(&totals, &observed, None);
    let mut unsupported = Vec::new();
    let mut unstable = Vec::new();
    for (family, removed) in &families {
        match saving(&totals, weights, Some(removed)) {
            None => unsupported.push(family.clone()),
            Some(result) if misses(Some(&result), floor) => unstable.push(family.clone()),
            Some(_) => {}
        }
    }
    unsupported.sort();
    unstable.sort();
    lost.sort();
    let hold = !lost.is_empty()
        || !unstable.is_empty()
        || !unsupported.is_empty()
        || misses(weighted.as_ref(), floor)
        || misses(actual.as_ref(), floor);
    let observed_saving = reported_saving(actual.as_ref())?;
    let weighted_saving = reported_saving(weighted.as_ref())?;
    let observed_json: Map<String, Value> = observed
        .iter()
        .map(|(key, value)| (key.clone(), json!(value)))
        .collect();
    let weights_json: Map<String, Value> = weights
        .iter()
        .map(|(key, value)| (key.clone(), json!(value)))
        .collect();
    Ok(json!({
        "model": model,
        "provider": provider,
        "min_saving_pct": floor,
        "hold": hold,
        "observed": observed_json,
        "weights": weights_json,
        "lost": lost,
        "unstable_families": unstable,
        "unsupported_families": unsupported,
        "observed_saving": observed_saving,
        "weighted_saving": weighted_saving,
    }))
}

fn accumulate(block: &mut Block, left: &(BigRational, bool), right: &(BigRational, bool)) {
    block[0] += rat_int(1);
    block[1] += left.0.clone();
    block[2] += rat_int(i64::from(u8::from(left.1)));
    block[3] += right.0.clone();
    block[4] += rat_int(i64::from(u8::from(right.1)));
}

fn suffix(arm: &Value) -> Result<Option<Value>> {
    let Some(object) = arm.as_object() else {
        return Err(VerificationError::Value("invalid arm".to_owned()));
    };
    let Some(rows) = object.get("receipts").and_then(Value::as_array) else {
        return Err(VerificationError::Value("invalid arm".to_owned()));
    };
    let mut exposures = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(object) = row.as_object() else {
            return Err(VerificationError::Value(
                "expected a nonnegative exposed count on every receipt".to_owned(),
            ));
        };
        let Some(count) = object.get("exposed").and_then(strict_i64) else {
            return Err(VerificationError::Value(
                "expected a nonnegative exposed count on every receipt".to_owned(),
            ));
        };
        if count < 0 {
            return Err(VerificationError::Value(
                "expected a nonnegative exposed count on every receipt".to_owned(),
            ));
        }
        exposures.push(count);
    }
    let Some(start) = exposures.iter().position(|count| *count > 0) else {
        return Ok(None);
    };
    let mut suffix_arm = Map::new();
    if let Some(verified) = object.get("verified") {
        suffix_arm.insert("verified".to_owned(), verified.clone());
    }
    suffix_arm.insert("receipts".to_owned(), Value::Array(rows[start..].to_vec()));
    Ok(Some(Value::Object(suffix_arm)))
}

fn has_exposure(pairs: &[Value]) -> bool {
    for pair in pairs {
        for arm_name in ["control", "variant"] {
            let Some(rows) = pair
                .get(arm_name)
                .and_then(|arm| arm.get("receipts"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            if rows.iter().any(|row| row.get("exposed").is_some()) {
                return true;
            }
        }
    }
    false
}

fn decision(suffix: &Value) -> Result<String> {
    let message = "expected decision_sha256 on the first exposed receipt";
    let digest = suffix
        .get("receipts")
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
        .and_then(Value::as_object)
        .and_then(|row| row.get("decision_sha256"))
        .and_then(Value::as_str)
        .filter(|digest| is_sha256_str(digest));
    digest
        .map(str::to_owned)
        .ok_or_else(|| VerificationError::Value(message.to_owned()))
}

fn opening_cache(suffix: Option<&Value>) -> Result<Option<(i64, i64)>> {
    let Some(suffix) = suffix else {
        return Ok(None);
    };
    let message = "expected cached_tokens and cache_write_tokens at first exposure";
    let cache = suffix
        .get("receipts")
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
        .and_then(Value::as_object)
        .and_then(|row| row.get("cache"))
        .and_then(Value::as_object);
    let Some(cache) = cache else {
        return Err(VerificationError::Value(message.to_owned()));
    };
    let Some(cached) = cache.get("cached_tokens").and_then(strict_i64) else {
        return Err(VerificationError::Value(message.to_owned()));
    };
    let Some(written) = cache.get("cache_write_tokens").and_then(strict_i64) else {
        return Err(VerificationError::Value(message.to_owned()));
    };
    Ok(Some((cached, written)))
}

#[allow(clippy::cognitive_complexity)]
fn check_exposure(
    report: &mut Map<String, Value>,
    pairs: &[Value],
    model: &str,
    provider: &str,
    weights: &BTreeMap<String, i64>,
    floor: i64,
    require_match: bool,
    limit: Option<i64>,
) -> Result<()> {
    let mut suffixes = Vec::new();
    let mut unmatched = Vec::new();
    let mut inactive = Vec::new();
    let mut drift = Vec::new();
    let mut cache_drift = Vec::new();
    for pair in pairs {
        let Some(id) = pair.get("id").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "unexpected pair fields".to_owned(),
            ));
        };
        let control_arm = pair.get("control").cloned().unwrap_or(Value::Null);
        let variant_arm = pair.get("variant").cloned().unwrap_or(Value::Null);
        let left = suffix(&control_arm)?;
        let right = suffix(&variant_arm)?;
        if require_match {
            let left_decision = left.as_ref().map(decision).transpose()?;
            let right_decision = right.as_ref().map(decision).transpose()?;
            if let (Some(left_decision), Some(right_decision)) = (left_decision, right_decision)
                && left_decision != right_decision
            {
                drift.push(id.to_owned());
            }
        }
        if let Some(limit) = limit {
            let control = opening_cache(left.as_ref())?;
            let variant = opening_cache(right.as_ref())?;
            if let (Some((cached_left, written_left)), Some((cached_right, written_right))) =
                (control, variant)
            {
                let tolerance = u64::try_from(limit).unwrap_or(u64::MAX);
                if cached_left.abs_diff(cached_right) > tolerance
                    || written_left.abs_diff(written_right) > tolerance
                {
                    cache_drift.push(id.to_owned());
                }
            }
        }
        match (left, right) {
            (None, None) => inactive.push(id.to_owned()),
            (Some(_), None) | (None, Some(_)) => unmatched.push(id.to_owned()),
            (Some(left), Some(right)) => {
                let Some(object) = pair.as_object() else {
                    return Err(VerificationError::Value(
                        "unexpected pair fields".to_owned(),
                    ));
                };
                let mut next = object.clone();
                next.insert("control".to_owned(), left);
                next.insert("variant".to_owned(), right);
                suffixes.push(Value::Object(next));
            }
        }
    }
    unmatched.sort();
    inactive.sort();
    drift.sort();
    cache_drift.sort();
    report.insert("unmatched_exposure".to_owned(), json!(unmatched));
    report.insert("unexposed".to_owned(), json!(inactive));
    report.insert("post_exposure".to_owned(), Value::Null);
    if require_match {
        let hold = !drift.is_empty();
        report.insert("decision_drift".to_owned(), json!(drift));
        if hold {
            report.insert("hold".to_owned(), Value::Bool(true));
        }
    }
    if let Some(limit) = limit {
        let hold = !cache_drift.is_empty();
        report.insert("max_cache_delta_tokens".to_owned(), json!(limit));
        report.insert("cache_drift".to_owned(), json!(cache_drift));
        if hold {
            report.insert("hold".to_owned(), Value::Bool(true));
        }
    }
    if !unmatched.is_empty() || !inactive.is_empty() {
        report.insert("hold".to_owned(), Value::Bool(true));
        return Ok(());
    }
    let post = evaluate(model, provider, &suffixes, weights, floor)?;
    let post_hold = post.get("hold").and_then(Value::as_bool).unwrap_or(true);
    report.insert("post_exposure".to_owned(), post);
    if post_hold {
        report.insert("hold".to_owned(), Value::Bool(true));
    }
    Ok(())
}

/// Screen paired cost savings under a target workload mix.
pub fn screen(
    model: &str,
    provider: &str,
    pairs: &Value,
    weights: &Value,
    min_saving_pct: i64,
) -> Result<Value> {
    screen_with_options(
        model,
        provider,
        pairs,
        weights,
        &ScreenOptions {
            min_saving_pct,
            ..ScreenOptions::default()
        },
    )
}

/// Screen paired cost savings with explicit matched-decision and cache options.
///
/// `require_matched_decisions` holds the full panel when the two arms of any
/// exposed pair commit to different decision digests. `max_cache_delta_tokens`
/// holds the panel when the first exposed request's read or write cache count
/// differs by more than the inclusive tolerance. Neither check drops spend or
/// later retries.
#[allow(clippy::manual_map, clippy::option_if_let_else)]
pub fn screen_with_options(
    model: &str,
    provider: &str,
    pairs: &Value,
    weights: &Value,
    options: &ScreenOptions,
) -> Result<Value> {
    if let Some(limit) = options.max_cache_delta_tokens
        && limit < 0
    {
        return Err(VerificationError::Value(
            "max_cache_delta_tokens must be a nonnegative integer".to_owned(),
        ));
    }
    if !(0..=100).contains(&options.min_saving_pct) {
        return Err(VerificationError::Value(
            "expected integer saving percentage from 0 to 100".to_owned(),
        ));
    }
    if provider.trim().is_empty() {
        return Err(VerificationError::Value("expected one provider".to_owned()));
    }
    let Some(weight_object) = weights.as_object().filter(|object| !object.is_empty()) else {
        return Err(VerificationError::Value(
            "expected positive integer workload counts".to_owned(),
        ));
    };
    let mut parsed_weights = BTreeMap::new();
    for (key, value) in weight_object {
        let Some(weight) = strict_i64(value) else {
            return Err(VerificationError::Value(
                "expected positive integer workload counts".to_owned(),
            ));
        };
        if weight <= 0 {
            return Err(VerificationError::Value(
                "expected positive integer workload counts".to_owned(),
            ));
        }
        parsed_weights.insert(key.clone(), weight);
    }
    let Some(pair_items) = pairs.as_array().filter(|items| !items.is_empty()) else {
        return Err(VerificationError::Value(
            "expected paired observations".to_owned(),
        ));
    };
    let report = evaluate(
        model,
        provider,
        pair_items,
        &parsed_weights,
        options.min_saving_pct,
    )?;
    let mut report_object = report.as_object().cloned().unwrap_or_default();
    if options.require_matched_decisions
        || options.max_cache_delta_tokens.is_some()
        || has_exposure(pair_items)
    {
        check_exposure(
            &mut report_object,
            pair_items,
            model,
            provider,
            &parsed_weights,
            options.min_saving_pct,
            options.require_matched_decisions,
            options.max_cache_delta_tokens,
        )?;
    }
    Ok(Value::Object(report_object))
}

/// Screen with the default zero-percent saving floor.
pub fn screen_default(
    model: &str,
    provider: &str,
    pairs: &Value,
    weights: &Value,
) -> Result<Value> {
    screen(model, provider, pairs, weights, 0)
}
