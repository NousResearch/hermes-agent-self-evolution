//! Bound target traffic represented by a panel, not quality or mix similarity.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{as_object, exact_u64, field, has_content, invalid, is_clean, json_uint};

/// Reduced coverage bounds and a verdict label.
struct Coverage {
    /// Lower bound numerator and denominator.
    lower: (u128, u128),
    /// Upper bound numerator and denominator.
    upper: (u128, u128),
    /// `covered`, `uncertain` or `shortfall`.
    decision: &'static str,
}

/// Greatest common divisor for positive integers.
fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

/// Reduce a fraction; a zero denominator selects the supplied default.
fn fraction(numerator: u128, denominator: u128, default: (u128, u128)) -> (u128, u128) {
    if denominator == 0 {
        return default;
    }
    let divisor = gcd(numerator, denominator);
    if divisor == 0 {
        return (numerator, denominator);
    }
    (numerator / divisor, denominator / divisor)
}

/// Checked multiplication of two unsigned totals.
fn multiply(left: u128, right: u128) -> Result<u128> {
    left.checked_mul(right)
        .ok_or_else(|| crate::error::InstrumentsError::Value("integer overflow".to_owned()))
}

/// Checked addition of two unsigned totals.
fn add(left: u128, right: u128) -> Result<u128> {
    left.checked_add(right)
        .ok_or_else(|| crate::error::InstrumentsError::Value("integer overflow".to_owned()))
}

/// Compute exact coverage bounds for a panel.
fn coverage(rows: &[(u64, u64, bool)], floor: u128) -> Result<Coverage> {
    let mut hit_lower = 0_u128;
    let mut hit_upper = 0_u128;
    let mut missed_lower = 0_u128;
    let mut missed_upper = 0_u128;
    for &(lower, upper, hit) in rows {
        if hit {
            hit_lower = add(hit_lower, u128::from(lower))?;
            hit_upper = add(hit_upper, u128::from(upper))?;
        } else {
            missed_lower = add(missed_lower, u128::from(lower))?;
            missed_upper = add(missed_upper, u128::from(upper))?;
        }
    }
    let lower = fraction(hit_lower, add(hit_lower, missed_upper)?, (0, 1));
    let upper = fraction(hit_upper, add(hit_upper, missed_lower)?, (1, 1));
    let mut decision = "uncertain";
    if add(hit_lower, missed_lower)? != 0 {
        let lower_scaled = multiply(100, lower.0)?;
        let lower_floor = multiply(floor, lower.1)?;
        let upper_scaled = multiply(100, upper.0)?;
        let upper_floor = multiply(floor, upper.1)?;
        if lower_scaled >= lower_floor {
            decision = "covered";
        } else if upper_scaled < upper_floor {
            decision = "shortfall";
        }
    }
    Ok(Coverage {
        lower,
        upper,
        decision,
    })
}

/// Convert a coverage report into its JSON object.
fn coverage_value(report: &Coverage) -> Result<Value> {
    let mut object = Map::new();
    object.insert(
        "lower".to_owned(),
        Value::Array(vec![json_uint(report.lower.0)?, json_uint(report.lower.1)?]),
    );
    object.insert(
        "upper".to_owned(),
        Value::Array(vec![json_uint(report.upper.0)?, json_uint(report.upper.1)?]),
    );
    object.insert(
        "decision".to_owned(),
        Value::String(report.decision.to_owned()),
    );
    Ok(Value::Object(object))
}

/// Bound exact route support and family-level support for a traffic panel.
pub fn screen(routes: &Value, min_coverage_pct: &Value) -> Result<Value> {
    let percent_message = "expected positive integer percentage up to 100";
    let floor = exact_u64(min_coverage_pct, percent_message)?;
    if !(1..=100).contains(&floor) {
        return invalid(percent_message);
    }
    let Some(items) = routes.as_array() else {
        return invalid("expected a nonempty route list");
    };
    if items.is_empty() {
        return invalid("expected a nonempty route list");
    }
    let mut seen = BTreeSet::new();
    let mut families = BTreeSet::new();
    let mut parsed = Vec::with_capacity(items.len());
    for item in items {
        let row_message =
            "expected provider, model, family, target lower, target upper and panel count";
        let Some(row) = item.as_array() else {
            return invalid(row_message);
        };
        if row.len() != 6 {
            return invalid(row_message);
        }
        let mut labels = Vec::with_capacity(3);
        for label in row.iter().take(3) {
            let Some(text) = label.as_str() else {
                return invalid("invalid route label");
            };
            if !has_content(text) || !is_clean(text) {
                return invalid("invalid route label");
            }
            labels.push(text.to_owned());
        }
        let interval_message = "invalid target interval or panel count";
        let lower = exact_u64(row.get(3).unwrap_or(&Value::Null), interval_message)?;
        let upper = exact_u64(row.get(4).unwrap_or(&Value::Null), interval_message)?;
        let count = exact_u64(row.get(5).unwrap_or(&Value::Null), interval_message)?;
        if lower > upper || (upper == 0 && count == 0) {
            return invalid(interval_message);
        }
        let Some(provider) = labels.first() else {
            return invalid("invalid route label");
        };
        let Some(model) = labels.get(1) else {
            return invalid("invalid route label");
        };
        let Some(family) = labels.get(2) else {
            return invalid("invalid route label");
        };
        if !seen.insert((provider.clone(), model.clone())) {
            return invalid("duplicate provider and model");
        }
        if count > 0 {
            families.insert(family.clone());
        }
        parsed.push((
            provider.clone(),
            model.clone(),
            family.clone(),
            lower,
            upper,
            count,
        ));
    }
    if families.is_empty() || !parsed.iter().any(|row| row.4 > 0) {
        return invalid("need both target traffic and panel observations");
    }
    let exact_rows: Vec<(u64, u64, bool)> =
        parsed.iter().map(|row| (row.3, row.4, row.5 > 0)).collect();
    let family_rows: Vec<(u64, u64, bool)> = parsed
        .iter()
        .map(|row| (row.3, row.4, families.contains(&row.2)))
        .collect();
    let exact = coverage(&exact_rows, u128::from(floor))?;
    let family_fit = coverage(&family_rows, u128::from(floor))?;
    let mut target_lower = 0_u128;
    let mut target_upper = 0_u128;
    let mut panel_calls = 0_u128;
    let mut unsupported = 0_u128;
    for row in &parsed {
        target_lower = add(target_lower, u128::from(row.3))?;
        target_upper = add(target_upper, u128::from(row.4))?;
        panel_calls = add(panel_calls, u128::from(row.5))?;
        if row.4 == 0 {
            unsupported = add(unsupported, u128::from(row.5))?;
        }
    }
    let mut result = Map::new();
    result.insert("hold".to_owned(), Value::Bool(exact.decision != "covered"));
    result.insert("exact".to_owned(), coverage_value(&exact)?);
    result.insert("family".to_owned(), coverage_value(&family_fit)?);
    result.insert(
        "target_calls".to_owned(),
        Value::Array(vec![json_uint(target_lower)?, json_uint(target_upper)?]),
    );
    result.insert("panel_calls".to_owned(), json_uint(panel_calls)?);
    result.insert(
        "panel_calls_without_target_support".to_owned(),
        json_uint(unsupported)?,
    );
    Ok(Value::Object(result))
}

/// Screen a panel object using the reference keyword names.
pub fn screen_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let routes = field(object, "routes", missing)?;
    let min_coverage_pct = field(object, "min_coverage_pct", missing)?;
    screen(routes, min_coverage_pct)
}
