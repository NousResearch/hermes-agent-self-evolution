//! Read the promotion verdict in `metrics.json` without trusting its label.
//!
//! A recorded refusal always stands. `improved` counts only when the
//! constraints, scores, p-value and protected rows in the same file support
//! it; otherwise the file is refused.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use serde_json::{Map, Value};

use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue_exact};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, strict_i64};

/// Significance level used by the evolution configuration.
pub const ALPHA: f64 = 0.05;
/// Run statuses that stopped before an edit could be evaluated.
pub const STOPPED: [&str; 2] = ["budget_exhausted", "evaluation_failed"];
/// Run statuses that always refuse an edit.
pub const REFUSED: [&str; 8] = [
    "budget_exhausted",
    "evaluation_failed",
    "no_change",
    "constraints_failed",
    "not_improved",
    "proxy_gain",
    "protected_veto",
    "source_changed",
];
/// Standard skill constraints recorded by a successful run.
pub const CONSTRAINTS: [&str; 5] = [
    "size_limit",
    "growth_limit",
    "content_retention",
    "non_empty",
    "skill_structure",
];

const FAILURE_KEYS: [&str; 5] = [
    "budget_stage",
    "failure_stage",
    "failure_type",
    "holdout_failure",
    "candidate_preserved",
];
const PROTECTED: [&str; 6] = [
    "verdict",
    "pass_threshold",
    "min_units",
    "dataset_digest",
    "categories",
    "rows",
];
const CATEGORY: [&str; 6] = [
    "rows",
    "units",
    "baseline_passing_rows",
    "baseline_passing_units",
    "regressed_rows",
    "covered",
];
const PROTECTED_ROW: [&str; 5] = [
    "ref",
    "case",
    "category",
    "baseline_passed",
    "evolved_passed",
];

fn gate_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(format!("gate report: {}", message.into()))
}

fn counts_error() -> VerificationError {
    gate_error("counts or seed are malformed")
}

fn need(ok: bool, why: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(gate_error(why)) }
}

fn exact_object<'a>(
    value: &'a Value,
    fields: &[&str],
    why: &str,
) -> Result<&'a Map<String, Value>> {
    let object = value.as_object().ok_or_else(|| gate_error(why))?;
    if object.len() != fields.len() || !fields.iter().all(|field| object.contains_key(*field)) {
        return Err(gate_error(why));
    }
    Ok(object)
}

fn unit(value: &Value) -> Option<f64> {
    let number = value.as_number()?;
    let score = number.as_f64()?;
    if score.is_finite() && (0.0..=1.0).contains(&score) {
        Some(score)
    } else {
        None
    }
}

fn unit_field(object: &Map<String, Value>, key: &str, why: &str) -> Result<f64> {
    object
        .get(key)
        .and_then(unit)
        .ok_or_else(|| gate_error(why))
}

fn score_list(object: &Map<String, Value>, key: &str, size: u64) -> Result<Vec<f64>> {
    let values = object
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| gate_error(format!("{key} is malformed")))?;
    if u64::try_from(values.len()).ok() != Some(size) {
        return Err(gate_error(format!("{key} is malformed")));
    }
    let mut scores = Vec::with_capacity(values.len());
    for value in values {
        scores.push(unit(value).ok_or_else(|| gate_error(format!("{key} is malformed")))?);
    }
    Ok(scores)
}

#[allow(clippy::float_cmp)]
fn exact_f64_eq(left: f64, right: f64) -> bool {
    left == right
}

fn same_numbers(left: &[f64], right: &[f64]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(a, b)| exact_f64_eq(*a, *b))
}

fn all_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

fn ratio_denominator(text: &str) -> bool {
    let mut bytes = text.bytes();
    match bytes.next() {
        Some(first) if first.is_ascii_digit() && first != b'0' => {}
        _ => return false,
    }
    bytes.all(|byte| byte.is_ascii_digit())
}

fn parse_ratio(text: &str) -> Option<BigRational> {
    let (numerator, denominator) = if let Some((numerator, denominator)) = text.split_once('/') {
        if !all_digits(numerator) || !ratio_denominator(denominator) {
            return None;
        }
        (numerator, denominator)
    } else {
        if !all_digits(text) {
            return None;
        }
        (text, "1")
    };
    let numerator = BigInt::parse_bytes(numerator.as_bytes(), 10)?;
    let denominator = BigInt::parse_bytes(denominator.as_bytes(), 10)?;
    if denominator.is_zero() {
        return None;
    }
    Some(BigRational::new(numerator, denominator))
}

fn floor_div(numerator: &BigInt, denominator: &BigInt) -> BigInt {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder.is_zero() || (remainder.is_negative() == denominator.is_negative()) {
        quotient
    } else {
        quotient - BigInt::one()
    }
}

/// Python `Fraction.limit_denominator` over the exact binary value.
fn limit_denominator(value: &BigRational, maximum: u64) -> BigRational {
    let maximum = BigInt::from(maximum);
    if value.denom() <= &maximum {
        return value.clone();
    }
    let mut p0 = BigInt::zero();
    let mut q0 = BigInt::one();
    let mut p1 = BigInt::one();
    let mut q1 = BigInt::zero();
    let mut numerator = value.numer().clone();
    let mut denominator = value.denom().clone();
    loop {
        let whole = floor_div(&numerator, &denominator);
        let q2 = q0.clone() + &whole * &q1;
        if q2 > maximum {
            break;
        }
        let prev_num = p1.clone();
        let prev_den = q1.clone();
        let cur_num = p0.clone() + &whole * &p1;
        p0 = prev_num;
        q0 = prev_den;
        p1 = cur_num;
        q1 = q2;
        let next_denominator = numerator.clone() - &whole * &denominator;
        numerator = denominator;
        denominator = next_denominator;
    }
    if q1.is_zero() {
        return value.clone();
    }
    let remaining = maximum - q0.clone();
    let scale = floor_div(&remaining, &q1);
    let bound1 = BigRational::new(p0 + scale.clone() * &p1, q0 + scale * &q1);
    let bound2 = BigRational::new(p1, q1);
    let delta1 = (bound1.clone() - value.clone()).abs();
    let delta2 = (bound2.clone() - value.clone()).abs();
    if delta2 <= delta1 { bound2 } else { bound1 }
}

fn exact_units(object: &Map<String, Value>, units: &[Vec<f64>]) -> Result<[Vec<BigRational>; 2]> {
    let rows = object
        .get("holdout_examples")
        .and_then(Value::as_u64)
        .ok_or_else(|| gate_error("counts or seed are malformed"))?;
    let fitness = object.get("fitness").and_then(Value::as_str);
    let mut exact = [Vec::new(), Vec::new()];
    if fitness == Some("exact") {
        need(
            !object.contains_key("judge_unit_ratios"),
            "exact answers carry judge ratios",
        )?;
        for (index, arm) in units.iter().enumerate() {
            let target = exact
                .get_mut(index)
                .ok_or_else(|| gate_error("unit scores are malformed"))?;
            for value in arm {
                let rational = BigRational::from_float(*value)
                    .ok_or_else(|| gate_error("unit scores are malformed"))?;
                target.push(limit_denominator(&rational, rows));
            }
        }
        return Ok(exact);
    }
    let saved = object
        .get("judge_unit_ratios")
        .and_then(Value::as_object)
        .filter(|saved| {
            saved.len() == 2 && saved.contains_key("baseline") && saved.contains_key("evolved")
        })
        .ok_or_else(|| gate_error("judge ratios are missing"))?;
    for (index, name) in ["baseline", "evolved"].iter().enumerate() {
        let arm = units
            .get(index)
            .ok_or_else(|| gate_error("unit scores are malformed"))?;
        let texts = saved
            .get(*name)
            .and_then(Value::as_array)
            .filter(|texts| texts.len() == arm.len())
            .ok_or_else(|| gate_error("judge ratios are malformed"))?;
        let target = exact
            .get_mut(index)
            .ok_or_else(|| gate_error("unit scores are malformed"))?;
        for text in texts {
            let text = text
                .as_str()
                .ok_or_else(|| gate_error("judge ratios are malformed"))?;
            target.push(parse_ratio(text).ok_or_else(|| gate_error("judge ratios are malformed"))?);
        }
        for (rational, score) in target.iter().zip(arm) {
            let matches = !rational.is_negative()
                && rational <= &BigRational::one()
                && rational.to_f64() == Some(*score);
            need(matches, "judge ratios contradict the unit scores")?;
        }
    }
    Ok(exact)
}

fn exact_mean(values: &[BigRational], count: u64) -> Option<BigRational> {
    if count == 0 {
        return None;
    }
    let mut sum = BigRational::zero();
    for value in values {
        sum += value.clone();
    }
    let count = BigRational::from_integer(BigInt::from(count));
    Some(sum / count)
}

fn exact_float(value: &BigRational) -> Result<f64> {
    value
        .to_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| gate_error("scores are malformed"))
}

fn isclose(left: f64, right: f64, relative: f64, absolute: f64) -> bool {
    if exact_f64_eq(left, right) {
        return true;
    }
    if !left.is_finite() || !right.is_finite() {
        return false;
    }
    (left - right).abs() <= (relative * left.abs().max(right.abs())).max(absolute)
}

fn check_scores(object: &Map<String, Value>) -> Result<[Vec<f64>; 2]> {
    let n = object
        .get("holdout_examples")
        .and_then(Value::as_u64)
        .filter(|value| *value >= 1)
        .ok_or_else(counts_error)?;
    let votes = object
        .get("holdout_units")
        .and_then(Value::as_u64)
        .filter(|value| *value >= 1)
        .ok_or_else(counts_error)?;
    let seed = object
        .get("seed")
        .and_then(strict_i64)
        .ok_or_else(counts_error)?;
    need(votes <= n, "counts or seed are malformed")?;
    let rows = [
        score_list(object, "baseline_scores", n)?,
        score_list(object, "evolved_scores", n)?,
    ];
    let units = [
        score_list(object, "baseline_unit_scores", votes)?,
        score_list(object, "evolved_unit_scores", votes)?,
    ];
    if votes == n {
        let [baseline_rows, evolved_rows] = &rows;
        let [baseline_units, evolved_units] = &units;
        need(
            same_numbers(baseline_rows, baseline_units)
                && same_numbers(evolved_rows, evolved_units),
            "unit scores contradict the row scores",
        )?;
    }
    if object.get("fitness").and_then(Value::as_str) == Some("exact") {
        let binary = rows
            .iter()
            .flatten()
            .all(|score| exact_f64_eq(*score, 0.0) || exact_f64_eq(*score, 1.0));
        need(binary, "exact answers must score 0 or 1")?;
    }
    let exact = exact_units(object, &units)?;
    let [exact_before, exact_after] = &exact;
    let before = exact_mean(exact_before, votes).ok_or_else(counts_error)?;
    let after = exact_mean(exact_after, votes).ok_or_else(counts_error)?;
    let improvement = after.clone() - before.clone();
    for (key, want) in [
        ("baseline_score", before.clone()),
        ("evolved_score", after.clone()),
        ("improvement", improvement),
    ] {
        let saved = unit_field(object, key, &format!("{key} contradicts the scores"))?;
        let want = exact_float(&want)?;
        need(
            isclose(saved, want, 1e-9, 1e-12),
            &format!("{key} contradicts the scores"),
        )?;
    }
    let saved = unit_field(object, "p_value", "p_value contradicts the scores")?;
    let options = PairedPermutationOptions {
        seed,
        ..PairedPermutationOptions::default()
    };
    let recomputed = paired_permutation_pvalue_exact(exact_before, exact_after, options)?;
    need(
        exact_f64_eq(saved, recomputed),
        "p_value contradicts the scores",
    )?;
    need(
        after > before && recomputed < ALPHA,
        "improved without a significant gain",
    )?;
    Ok(rows)
}

fn is_protected_ref(value: Option<&Value>) -> bool {
    value
        .and_then(Value::as_str)
        .and_then(|text| text.strip_prefix("sha256:"))
        .is_some_and(is_sha256_str)
}

fn category_count(object: &Map<String, Value>, key: &str) -> Result<u64> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| gate_error("protected category is malformed"))
}

fn check_protected(
    audit: &Value,
    baseline_scores: &[f64],
    evolved_scores: &[f64],
    single_rows: bool,
) -> Result<()> {
    let audit = exact_object(audit, &PROTECTED, "protected rows did not pass")?;
    need(
        audit.get("verdict").and_then(Value::as_str) == Some("passed"),
        "protected rows did not pass",
    )?;
    let bar = audit
        .get("pass_threshold")
        .and_then(unit)
        .filter(|value| *value > 0.0)
        .ok_or_else(|| gate_error("protected rule is malformed"))?;
    let floor = audit
        .get("min_units")
        .and_then(Value::as_u64)
        .filter(|value| *value >= 1)
        .ok_or_else(|| gate_error("protected rule is malformed"))?;
    need(
        is_protected_ref(audit.get("dataset_digest")),
        "protected rule is malformed",
    )?;
    let found = audit
        .get("categories")
        .and_then(Value::as_object)
        .filter(|categories| !categories.is_empty())
        .ok_or_else(|| gate_error("protected audit is empty"))?;
    let rows = audit
        .get("rows")
        .and_then(Value::as_array)
        .ok_or_else(|| gate_error("protected audit is empty"))?;
    let mut seen: BTreeMap<String, (u64, u64)> =
        found.keys().map(|name| (name.clone(), (0, 0))).collect();
    let mut last = 0_u64;
    for row in rows {
        let row = exact_object(row, &PROTECTED_ROW, "protected row is malformed")?;
        need(
            is_protected_ref(row.get("ref")),
            "protected row is malformed",
        )?;
        let case = row
            .get("case")
            .and_then(Value::as_u64)
            .filter(|case| *case > last)
            .ok_or_else(|| gate_error("protected row is malformed"))?;
        let row_count = u64::try_from(baseline_scores.len())
            .map_err(|_| gate_error("protected row is malformed"))?;
        need(case <= row_count, "protected row is malformed")?;
        last = case;
        let index = usize::try_from(case.saturating_sub(1))
            .map_err(|_| gate_error("protected row is malformed"))?;
        let baseline_score = baseline_scores
            .get(index)
            .copied()
            .ok_or_else(|| gate_error("protected row is malformed"))?;
        let evolved_score = evolved_scores
            .get(index)
            .copied()
            .ok_or_else(|| gate_error("protected row is malformed"))?;
        let category = row
            .get("category")
            .and_then(Value::as_str)
            .filter(|category| seen.contains_key(*category))
            .ok_or_else(|| gate_error("protected row is malformed"))?;
        let baseline_passed = row
            .get("baseline_passed")
            .and_then(Value::as_bool)
            .ok_or_else(|| gate_error("protected row is malformed"))?;
        let evolved_passed = row
            .get("evolved_passed")
            .and_then(Value::as_bool)
            .ok_or_else(|| gate_error("protected row is malformed"))?;
        for (score, passed) in [
            (baseline_score, baseline_passed),
            (evolved_score, evolved_passed),
        ] {
            need(
                exact_f64_eq(score, bar) || (score > bar) == passed,
                "protected row contradicts its scores",
            )?;
        }
        need(
            !baseline_passed || evolved_passed,
            "a protected row was lost",
        )?;
        let (rows_seen, passing_seen) = seen
            .get_mut(category)
            .ok_or_else(|| gate_error("protected row is malformed"))?;
        *rows_seen = rows_seen
            .checked_add(1)
            .ok_or_else(|| gate_error("protected row is malformed"))?;
        if baseline_passed {
            *passing_seen = passing_seen
                .checked_add(1)
                .ok_or_else(|| gate_error("protected row is malformed"))?;
        }
    }
    for (name, total) in found {
        let total = exact_object(total, &CATEGORY, "protected category is malformed")?;
        let rows_total = category_count(total, "rows")?;
        let units = category_count(total, "units")?;
        let baseline_rows = category_count(total, "baseline_passing_rows")?;
        let baseline_units = category_count(total, "baseline_passing_units")?;
        let regressed = category_count(total, "regressed_rows")?;
        let (rows_seen, passing_seen) = seen
            .get(name)
            .copied()
            .ok_or_else(|| gate_error("protected category contradicts its rows"))?;
        need(
            rows_total == rows_seen && baseline_rows == passing_seen && regressed == 0,
            "protected category contradicts its rows",
        )?;
        let covered = total.get("covered") == Some(&Value::Bool(true));
        need(
            covered
                && floor <= baseline_units
                && baseline_units <= units.min(passing_seen)
                && units <= rows_seen
                && (!single_rows || (units == rows_seen && baseline_units == passing_seen)),
            "protected category is not covered",
        )?;
    }
    Ok(())
}

/// Recorded refusals, or an empty list for a supported `improved`.
///
/// Returns a value error when the gate report cannot be trusted.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed or contradictory gate
/// fields, and [`VerificationError::Stats`] when the paired test cannot run.
pub fn vetoes(gate: &Value, candidate: &str, current: &str) -> Result<Vec<String>> {
    let gate = gate.as_object().ok_or_else(|| gate_error("no status"))?;
    let status = gate
        .get("status")
        .and_then(Value::as_str)
        .ok_or_else(|| gate_error("no status"))?;
    need(
        status == "improved" || REFUSED.contains(&status),
        "unknown status",
    )?;
    let early = STOPPED.contains(&status)
        && !gate.contains_key("evolved_sha256")
        && !gate.contains_key("baseline_sha256");
    let digests_match = gate.get("evolved_sha256").and_then(Value::as_str) == Some(candidate)
        && gate.get("baseline_sha256").and_then(Value::as_str) == Some(current);
    need(early || digests_match, "it is for other skills")?;
    if status != "improved" {
        let lost = gate
            .get("protected_holdout")
            .and_then(Value::as_object)
            .and_then(|audit| audit.get("verdict"))
            .and_then(Value::as_str)
            .is_some_and(|verdict| verdict == "regression" || verdict == "insufficient_coverage");
        let mut reasons = vec![format!("existing gate: {status}")];
        if lost {
            reasons.push("existing gate: protected rows not passed".to_owned());
        }
        return Ok(reasons);
    }
    need(
        matches!(
            gate.get("fitness").and_then(Value::as_str),
            Some("judge" | "exact")
        ),
        "this fitness cannot establish an improvement",
    )?;
    need(
        !FAILURE_KEYS.iter().any(|key| gate.contains_key(*key)),
        "improved with a recorded failure",
    )?;
    let checks = gate
        .get("constraints")
        .and_then(Value::as_array)
        .ok_or_else(|| gate_error("constraints are malformed"))?;
    let mut names = BTreeSet::new();
    let mut all_passed = true;
    for check in checks {
        let check = exact_object(
            check,
            &["name", "passed", "message"],
            "constraints are malformed",
        )?;
        let name = check
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| gate_error("constraints are malformed"))?;
        check
            .get("message")
            .and_then(Value::as_str)
            .ok_or_else(|| gate_error("constraints are malformed"))?;
        names.insert(name);
        if check.get("passed") != Some(&Value::Bool(true)) {
            all_passed = false;
        }
    }
    need(
        names.len() == checks.len() && CONSTRAINTS.iter().all(|name| names.contains(*name)),
        "constraints are missing or repeated",
    )?;
    need(
        gate.get("constraints_passed") == Some(&Value::Bool(true)) && all_passed,
        "constraints did not pass",
    )?;
    let [baseline_rows, evolved_rows] = check_scores(gate)?;
    if gate.contains_key("protected_holdout") {
        let n = gate.get("holdout_examples").and_then(Value::as_u64);
        let votes = gate.get("holdout_units").and_then(Value::as_u64);
        let single_rows = n == votes;
        let audit = gate
            .get("protected_holdout")
            .ok_or_else(|| gate_error("protected rows did not pass"))?;
        check_protected(audit, &baseline_rows, &evolved_rows, single_rows)?;
    }
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn scores(p_value: &Value) -> Map<String, Value> {
        json!({
            "holdout_examples": 6,
            "holdout_units": 6,
            "seed": 0,
            "baseline_scores": [0, 0, 0, 0, 0, 0],
            "evolved_scores": [1, 1, 1, 1, 1, 1],
            "baseline_unit_scores": [0, 0, 0, 0, 0, 0],
            "evolved_unit_scores": [1, 1, 1, 1, 1, 1],
            "fitness": "exact",
            "baseline_score": 0,
            "evolved_score": 1,
            "improvement": 1,
            "p_value": p_value,
        })
        .as_object()
        .cloned()
        .unwrap_or_default()
    }

    #[test]
    fn significance_uses_the_exact_recomputed_p_value() {
        assert!(check_scores(&scores(&json!(1.0 / 64.0))).is_ok());
        assert!(check_scores(&scores(&json!(0.062_500_000_000_000_01))).is_err());
    }
}
