//! Shortlist a pytest order for timing, never for final grading.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use serde_json::{Map, Value, json};

use crate::decimal::Decimal;
use crate::error::{Result, VerificationError};
use crate::json::repr_f64;
use crate::order_equivalence::{check_inventory, compare_with_sites, validate_report};
use crate::util::{bigint_value, rational_to_f64};

fn pair_rows<'a>(panel: &'a Value, case: &str) -> Result<(&'a Value, &'a Value)> {
    let Some(pair) = panel.get(case).and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "expected a named [broken, fixed] pair".to_owned(),
        ));
    };
    if pair.len() != 2 {
        return Err(VerificationError::Value(
            "expected a named [broken, fixed] pair".to_owned(),
        ));
    }
    Ok((&pair[0], &pair[1]))
}

fn check_panel(panel: &Value, control: &Value) -> Result<()> {
    let Some(object) = panel.as_object().filter(|object| !object.is_empty()) else {
        return Err(VerificationError::Value(
            "expected the complete control case roster".to_owned(),
        ));
    };
    let Some(control_object) = control.as_object() else {
        return Err(VerificationError::Value(
            "expected the complete control case roster".to_owned(),
        ));
    };
    if object.len() != control_object.len()
        || !object.keys().all(|key| control_object.contains_key(key))
    {
        return Err(VerificationError::Value(
            "expected the complete control case roster".to_owned(),
        ));
    }
    for (case, pair_value) in object {
        if case.trim().is_empty() {
            return Err(VerificationError::Value(
                "expected a named [broken, fixed] pair".to_owned(),
            ));
        }
        let Some(pair) = pair_value.as_array().filter(|pair| pair.len() == 2) else {
            return Err(VerificationError::Value(
                "expected a named [broken, fixed] pair".to_owned(),
            ));
        };
        for row in pair {
            let valid = row
                .as_object()
                .is_some_and(|object| object.contains_key("execution_order"));
            if !valid {
                return Err(VerificationError::Value(
                    "selection requires execution order".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

fn prefix_nodes(red: &Value) -> Result<usize> {
    let Some(order) = red.get("execution_order").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "selection requires execution order".to_owned(),
        ));
    };
    let Some(sites) = red.get("failure_sites").and_then(Value::as_object) else {
        return Err(VerificationError::Value("missing failure sites".to_owned()));
    };
    for (index, node) in order.iter().enumerate() {
        if let Some(name) = node.as_str()
            && sites.contains_key(name)
        {
            return Ok(index + 1);
        }
    }
    Err(VerificationError::Value(
        "missing failure site in execution order".to_owned(),
    ))
}

/// Shortlist a pytest order by its reproduction prefix length.
pub fn select(control: &Value, candidates: &Value) -> Result<Value> {
    check_panel(control, control)?;
    let Some(candidate_map) = candidates
        .as_object()
        .filter(|object| !object.is_empty() && object.keys().all(|key| !key.trim().is_empty()))
    else {
        return Err(VerificationError::Value(
            "expected named candidate panels".to_owned(),
        ));
    };
    let control_object = control.as_object().ok_or_else(|| {
        VerificationError::Value("expected the complete control case roster".to_owned())
    })?;
    for pair in control_object.values() {
        let Some(pair) = pair.as_array().filter(|pair| pair.len() == 2) else {
            return Err(VerificationError::Value(
                "expected a named [broken, fixed] pair".to_owned(),
            ));
        };
        compare_with_sites(&pair[0], &pair[1], &pair[0], &pair[1], true)?;
    }
    let mut baseline = 0_usize;
    for (case, _) in control_object {
        let (red, _) = pair_rows(control, case)?;
        baseline += prefix_nodes(red)?;
    }
    let mut best = baseline;
    let mut selected: Option<String> = None;
    let mut rejected = Map::new();
    for (name, panel) in candidate_map {
        check_panel(panel, control)?;
        let mut bad = Vec::new();
        for case in control_object.keys() {
            let (red, green) = pair_rows(control, case)?;
            let candidate_pair = panel.get(case).and_then(Value::as_array);
            let Some(candidate_pair) = candidate_pair.filter(|pair| pair.len() == 2) else {
                return Err(VerificationError::Value(
                    "expected a named [broken, fixed] pair".to_owned(),
                ));
            };
            let result =
                compare_with_sites(red, green, &candidate_pair[0], &candidate_pair[1], true)?;
            if result.get("equivalent").and_then(Value::as_bool) != Some(true) {
                bad.push(case.clone());
            }
        }
        if !bad.is_empty() {
            bad.sort();
            rejected.insert(name.clone(), json!(bad));
            continue;
        }
        let Some(panel_object) = panel.as_object() else {
            continue;
        };
        let mut total = 0_usize;
        for case in panel_object.keys() {
            let (red, _) = pair_rows(panel, case)?;
            total += prefix_nodes(red)?;
        }
        if total < best {
            best = total;
            selected = Some(name.clone());
        }
    }
    Ok(json!({
        "selected": selected,
        "control_nodes": baseline,
        "prefix_nodes": best,
        "rejected": rejected,
    }))
}

fn seconds_value(value: Option<&Value>, allow_zero: bool) -> Result<BigRational> {
    let Some(value) = value else {
        return Err(VerificationError::Value("invalid duration".to_owned()));
    };
    let Some(number) = value.as_number() else {
        return Err(VerificationError::Value("invalid duration".to_owned()));
    };
    let decimal = Decimal::from_value(value)
        .ok_or_else(|| VerificationError::Value("invalid duration".to_owned()))?;
    let float_negative = number
        .as_f64()
        .is_some_and(|float| !float.is_finite() || float < 0.0);
    if decimal.is_negative() || float_negative {
        return Err(VerificationError::Value("invalid duration".to_owned()));
    }
    if !allow_zero && decimal.is_zero() {
        return Err(VerificationError::Value("invalid duration".to_owned()));
    }
    decimal
        .to_rational()
        .ok_or_else(|| VerificationError::Value("invalid duration".to_owned()))
}

fn seconds_float(value: f64, allow_zero: bool) -> Result<BigRational> {
    if !value.is_finite() || value < 0.0 || (!allow_zero && value == 0.0) {
        return Err(VerificationError::Value("invalid duration".to_owned()));
    }
    Decimal::parse(&repr_f64(value))
        .and_then(|decimal| decimal.to_rational())
        .ok_or_else(|| VerificationError::Value("invalid duration".to_owned()))
}

fn node_strings(row: &Value, key: &str) -> Result<BTreeSet<String>> {
    let Some(items) = row.get(key).and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "timed run does not reproduce full-run prefix".to_owned(),
        ));
    };
    let mut output = BTreeSet::new();
    for item in items {
        let Some(text) = item.as_str() else {
            return Err(VerificationError::Value(
                "timed run does not reproduce full-run prefix".to_owned(),
            ));
        };
        output.insert(text.to_owned());
    }
    Ok(output)
}

fn timed_prefix(run: &Value, full: &Value) -> Result<BigRational> {
    validate_report(run, false)?;
    check_inventory(full, &[run])?;
    let prefix_len = prefix_nodes(full)?;
    let Some(full_order) = full.get("execution_order").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "timed run does not reproduce full-run prefix".to_owned(),
        ));
    };
    let prefix: Vec<Value> = full_order[..full_order.len().min(prefix_len)].to_vec();
    let Some(last_node) = prefix.last().and_then(Value::as_str) else {
        return Err(VerificationError::Value(
            "timed run does not reproduce full-run prefix".to_owned(),
        ));
    };
    let Some(full_nodes) = full.get("nodes").and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "timed run does not reproduce full-run prefix".to_owned(),
        ));
    };
    let mut expected_nodes = Map::new();
    for node in &prefix {
        let Some(name) = node.as_str() else {
            return Err(VerificationError::Value(
                "timed run does not reproduce full-run prefix".to_owned(),
            ));
        };
        let Some(events) = full_nodes.get(name) else {
            return Err(VerificationError::Value(
                "timed run does not reproduce full-run prefix".to_owned(),
            ));
        };
        expected_nodes.insert(name.to_owned(), events.clone());
    }
    let run_covered = node_strings(run, "covered")?;
    let full_covered = node_strings(full, "covered")?;
    let prefix_names: BTreeSet<String> = prefix
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    let expected_covered: BTreeSet<String> =
        prefix_names.intersection(&full_covered).cloned().collect();
    let full_site = full
        .get("failure_sites")
        .and_then(Value::as_object)
        .and_then(|sites| sites.get(last_node))
        .cloned()
        .ok_or_else(|| {
            VerificationError::Value("timed run does not reproduce full-run prefix".to_owned())
        })?;
    let mut expected_sites = Map::new();
    expected_sites.insert(last_node.to_owned(), full_site);
    let matching = run.get("source_sha256") == full.get("source_sha256")
        && run
            .get("execution_order")
            .is_some_and(|order| order == &Value::Array(prefix))
        && run
            .get("nodes")
            .is_some_and(|nodes| nodes == &Value::Object(expected_nodes))
        && run_covered == expected_covered
        && run
            .get("failure_sites")
            .is_some_and(|sites| sites == &Value::Object(expected_sites));
    if !matching {
        return Err(VerificationError::Value(
            "timed run does not reproduce full-run prefix".to_owned(),
        ));
    }
    seconds_value(run.get("seconds"), false)
}

fn floor_div_rational(numerator: &BigRational, denominator: &BigRational) -> BigInt {
    (numerator / denominator).floor().to_integer()
}

fn discovery_investment(
    control: &Value,
    candidates: &Value,
    extra_seconds: f64,
) -> Result<BigRational> {
    let mut investment = seconds_float(extra_seconds, true)?;
    let mut panels: Vec<&Value> = vec![control];
    if let Some(candidate_map) = candidates.as_object() {
        panels.extend(candidate_map.values());
    }
    for panel in &panels {
        let Some(panel_object) = panel.as_object() else {
            continue;
        };
        for pair in panel_object.values() {
            let Some(pair) = pair.as_array().filter(|pair| pair.len() == 2) else {
                return Err(VerificationError::Value(
                    "expected a named [broken, fixed] pair".to_owned(),
                ));
            };
            for row in pair {
                investment += seconds_value(row.get("seconds"), false)?;
            }
        }
    }
    Ok(investment)
}

/// Screen a timed shortlist against its one-time discovery cost.
#[allow(clippy::too_many_arguments)]
pub fn payback(
    control: &Value,
    candidates: &Value,
    timings: &Value,
    extra_seconds: f64,
    timed_candidate: &str,
    sweeps: i64,
) -> Result<Value> {
    let selection = select(control, candidates)?;
    let selected = selection.get("selected").and_then(Value::as_str);
    if selected != Some(timed_candidate) {
        return Err(VerificationError::Value(
            "no eligible shortlist to time".to_owned(),
        ));
    }
    let Some(timing_object) = timings.as_object() else {
        return Err(VerificationError::Value(
            "invalid sweep count or timing roster".to_owned(),
        ));
    };
    let Some(control_object) = control.as_object() else {
        return Err(VerificationError::Value(
            "invalid sweep count or timing roster".to_owned(),
        ));
    };
    if sweeps < 0
        || timing_object.len() != control_object.len()
        || !control_object
            .keys()
            .all(|key| timing_object.contains_key(key))
    {
        return Err(VerificationError::Value(
            "invalid sweep count or timing roster".to_owned(),
        ));
    }
    let mut investment = discovery_investment(control, candidates, extra_seconds)?;
    let candidate_panel = candidates
        .get(timed_candidate)
        .ok_or_else(|| VerificationError::Value("no eligible shortlist to time".to_owned()))?;
    let mut saving = BigRational::zero();
    for (case, runs_value) in timing_object {
        let Some(runs) = runs_value.as_array().filter(|runs| runs.len() == 4) else {
            return Err(VerificationError::Value(
                "expected chronological ABBA or BAAB timing reports".to_owned(),
            ));
        };
        let arms: Vec<Option<&str>> = runs
            .iter()
            .map(|row| row.get("arm").and_then(Value::as_str))
            .collect();
        let sequence: Vec<&str> = arms.iter().filter_map(|arm| *arm).collect();
        let abba = ["A", "B", "B", "A"];
        let baab = ["B", "A", "A", "B"];
        if sequence.as_slice() != abba.as_slice() && sequence.as_slice() != baab.as_slice() {
            return Err(VerificationError::Value(
                "expected chronological ABBA or BAAB timing reports".to_owned(),
            ));
        }
        let (control_red, _) = pair_rows(control, case)?;
        let (candidate_red, _) = pair_rows(candidate_panel, case)?;
        let mut times = Vec::with_capacity(4);
        for row in runs {
            let arm = row.get("arm").and_then(Value::as_str).unwrap_or("");
            let full = if arm == "A" {
                control_red
            } else {
                candidate_red
            };
            let elapsed = timed_prefix(row, full)?;
            investment += elapsed.clone();
            times.push(elapsed);
        }
        let sign: i64 = if runs[0].get("arm").and_then(Value::as_str) == Some("A") {
            1
        } else {
            -1
        };
        let sign = BigRational::from_integer(BigInt::from(sign));
        let first = sign.clone() * (times[0].clone() - times[2].clone());
        let second = sign * (times[3].clone() - times[1].clone());
        saving += if first <= second { first } else { second };
    }
    let threshold = if saving.is_positive() {
        Some(floor_div_rational(&investment, &saving) + BigInt::from(1))
    } else {
        None
    };
    let selected_ok = threshold
        .as_ref()
        .is_some_and(|threshold| BigInt::from(sweeps) >= threshold.clone());
    let net = BigRational::from_integer(BigInt::from(sweeps)) * saving.clone() - investment.clone();
    let break_even = match threshold {
        Some(ref value) => bigint_value(value)?,
        None => Value::Null,
    };
    Ok(json!({
        "selected": if selected_ok { Some(timed_candidate) } else { None },
        "break_even": break_even,
        "investment_seconds": rational_to_f64(&investment)?,
        "saving_per_sweep": rational_to_f64(&saving)?,
        "net_seconds": rational_to_f64(&net)?,
    }))
}
