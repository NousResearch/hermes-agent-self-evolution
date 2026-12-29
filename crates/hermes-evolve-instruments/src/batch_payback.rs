//! Offline payback screen for a single serial verification batch.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::{InstrumentsError, Result};
use crate::value::{
    as_object, checked_add_i128, checked_mul_i128, exact_u64, field, invalid, is_digest_str,
    json_int, require_digest, same_keys,
};

/// Validate one timing row and return nanoseconds and verdict digest.
fn parse_timing_row(value: &Value) -> Result<(u64, String)> {
    let message = "expected positive nanoseconds and a verdict digest";
    let row = as_object(value, message)?;
    if !crate::value::keys_equal(row, &["ns", "verdict"]) {
        return invalid(message);
    }
    let nanoseconds = field(row, "ns", message)?;
    let nanoseconds = exact_u64(nanoseconds, message)?;
    if nanoseconds == 0 {
        return invalid(message);
    }
    let verdict_value = field(row, "verdict", message)?;
    let verdict = require_digest(verdict_value, message)?.to_owned();
    Ok((nanoseconds, verdict))
}

/// Clip identical verdicts stored on both arms before payback arithmetic.
fn validate_roster_rows(control: &Value, variant: &Value) -> Result<Vec<(String, u64, u64)>> {
    let roster_message = "expected matching nonempty source rosters";
    let control_object = as_object(control, roster_message)?;
    let variant_object = as_object(variant, roster_message)?;
    if control_object.is_empty() || !same_keys(control_object, variant_object) {
        return invalid(roster_message);
    }
    let mut parsed = Vec::with_capacity(control_object.len());
    for (key, control_value) in control_object {
        if !is_digest_str(key) {
            return invalid("invalid source digest");
        }
        let (control_ns, left_verdict) = parse_timing_row(control_value)?;
        let (variant_ns, right_verdict) = parse_timing_row(
            variant_object
                .get(key)
                .ok_or_else(|| InstrumentsError::Value(roster_message.to_owned()))?,
        )?;
        if left_verdict != right_verdict {
            return invalid("grade changed for a matched source");
        }
        parsed.push((key.clone(), control_ns, variant_ns));
    }
    Ok(parsed)
}

/// Screen a timed batch against fixed setup, calibration and audit costs.
///
/// Pass `eligible` as `None` for the unfiltered roster sentinel, or as
/// `Some(value)` for an explicit eligible source list.
pub fn screen(
    control: &Value,
    variant: &Value,
    setup_ns: &Value,
    calibration_ns: &Value,
    audit_ns: &Value,
    target_bps: &Value,
    eligible: Option<&Value>,
) -> Result<Value> {
    let cost_message = "expected nonnegative integer costs and basis points";
    let setup = exact_u64(setup_ns, cost_message)?;
    let calibration = exact_u64(calibration_ns, cost_message)?;
    let audit = exact_u64(audit_ns, cost_message)?;
    let target = exact_u64(target_bps, cost_message)?;
    if target >= 10_000 {
        return invalid("target must be below 100%");
    }
    let roster = validate_roster_rows(control, variant)?;
    let measured = roster.len();
    let lookup: BTreeMap<String, (u64, u64)> = roster
        .iter()
        .map(|(key, control_ns, variant_ns)| (key.clone(), (*control_ns, *variant_ns)))
        .collect();
    let selected: Vec<(u64, u64)> = match eligible {
        None => roster
            .iter()
            .map(|(_, control_ns, variant_ns)| (*control_ns, *variant_ns))
            .collect(),
        Some(value) => {
            let message = "expected distinct eligible sources from the measured roster";
            let Some(items) = value.as_array() else {
                return invalid(message);
            };
            if items.is_empty() {
                return invalid(message);
            }
            let mut seen = BTreeSet::new();
            let mut chosen = Vec::with_capacity(items.len());
            for item in items {
                let Some(key) = item.as_str() else {
                    return invalid(message);
                };
                if !seen.insert(key.to_owned()) || !lookup.contains_key(key) {
                    return invalid(message);
                }
                if let Some(&pair) = lookup.get(key) {
                    chosen.push(pair);
                }
            }
            chosen
        }
    };
    let fixed = i128::from(setup)
        .checked_add(i128::from(calibration))
        .and_then(|partial| partial.checked_add(i128::from(audit)))
        .ok_or_else(|| InstrumentsError::Value("integer overflow".to_owned()))?;
    let count = i128::try_from(selected.len()).unwrap_or(i128::MAX);
    let mut elapsed = 0_i128;
    let mut warm = 0_i128;
    let factor = i128::from(10_000_u64 - target);
    let mut margins = Vec::with_capacity(selected.len());
    for (control_ns, variant_ns) in selected {
        elapsed = checked_add_i128(elapsed, i128::from(control_ns))?;
        warm = checked_add_i128(warm, i128::from(variant_ns))?;
        let margin = checked_mul_i128(factor, i128::from(control_ns))?
            .checked_sub(checked_mul_i128(10_000, i128::from(variant_ns))?)
            .ok_or_else(|| InstrumentsError::Value("integer overflow".to_owned()))?;
        margins.push(margin);
    }
    let mut total = 0_i128;
    for margin in &margins {
        total = checked_add_i128(total, *margin)?;
    }
    let fixed_scaled = checked_mul_i128(fixed, 10_000)?;
    let target_uses = if total > 0 {
        let numerator = checked_mul_i128(checked_mul_i128(fixed, 10_000)?, count)?;
        let uses = numerator
            .checked_div(total)
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| InstrumentsError::Value("integer overflow".to_owned()))?;
        Some(uses)
    } else {
        None
    };
    let meets_target = total > fixed_scaled;
    let best_margin = margins.iter().copied().max().unwrap_or(0).max(0);
    let remaining = total
        .checked_sub(best_margin)
        .ok_or_else(|| InstrumentsError::Value("integer overflow".to_owned()))?;
    let hold = remaining <= fixed_scaled;
    let variant_ns = checked_add_i128(warm, fixed)?;
    let net_ns = elapsed
        .checked_sub(variant_ns)
        .ok_or_else(|| InstrumentsError::Value("integer overflow".to_owned()))?;

    let mut result = Map::new();
    result.insert("pairs".to_owned(), json_int(count)?);
    result.insert(
        "excluded".to_owned(),
        json_int(i128::try_from(measured).unwrap_or(i128::MAX) - count)?,
    );
    result.insert("control_ns".to_owned(), json_int(elapsed)?);
    result.insert("variant_ns".to_owned(), json_int(variant_ns)?);
    result.insert("net_ns".to_owned(), json_int(net_ns)?);
    result.insert(
        "target_uses".to_owned(),
        match target_uses {
            Some(uses) => json_int(uses)?,
            None => Value::Null,
        },
    );
    result.insert("meets_target".to_owned(), Value::Bool(meets_target));
    result.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(result))
}

/// Screen a panel object with the reference keyword names.
pub fn screen_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let control = field(object, "control", missing)?;
    let variant = field(object, "variant", missing)?;
    let setup_ns = field(object, "setup_ns", missing)?;
    let calibration_ns = field(object, "calibration_ns", missing)?;
    let audit_ns = field(object, "audit_ns", missing)?;
    let target_bps = field(object, "target_bps", missing)?;
    let eligible = object.get("eligible");
    screen(
        control,
        variant,
        setup_ns,
        calibration_ns,
        audit_ns,
        target_bps,
        eligible,
    )
}
