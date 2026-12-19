//! Count-only workload checks without outcomes, inference, or allocation.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::strict_i64;
use crate::util::{bigint_value, rational_to_f64};

fn validate_counts(value: &Value) -> Result<BTreeMap<String, BigInt>> {
    let Some(object) = value.as_object().filter(|object| !object.is_empty()) else {
        return Err(VerificationError::Value(
            "expected nonempty count mappings".to_owned(),
        ));
    };
    let mut output = BTreeMap::new();
    for (key, count) in object {
        if key.is_empty() || key.trim() != key {
            return Err(VerificationError::Value(
                "expected named strata with positive integer counts".to_owned(),
            ));
        }
        let Some(count) = strict_i64(count).filter(|count| *count > 0) else {
            return Err(VerificationError::Value(
                "expected named strata with positive integer counts".to_owned(),
            ));
        };
        output.insert(key.clone(), BigInt::from(count));
    }
    Ok(output)
}

fn div_floor(numerator: &BigInt, denominator: &BigInt) -> BigInt {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if !remainder.is_zero() && numerator.is_negative() != denominator.is_negative() {
        quotient - BigInt::one()
    } else {
        quotient
    }
}

fn big_min(left: &BigInt, right: &BigInt) -> BigInt {
    if left <= right {
        left.clone()
    } else {
        right.clone()
    }
}

fn big_max_one(value: BigInt) -> BigInt {
    if value < BigInt::one() {
        BigInt::one()
    } else {
        value
    }
}

fn excess(
    key: &str,
    allocation: &BTreeMap<String, BigInt>,
    target: &BTreeMap<String, BigInt>,
    total: &BigInt,
    size: &BigInt,
) -> BigInt {
    let allocated = allocation.get(key).cloned().unwrap_or_else(BigInt::zero);
    let wanted = target.get(key).cloned().unwrap_or_else(BigInt::zero);
    allocated * total - wanted * size
}

fn donor(
    allocation: &BTreeMap<String, BigInt>,
    target: &BTreeMap<String, BigInt>,
    total: &BigInt,
    size: &BigInt,
) -> Result<String> {
    let mut best: Option<(String, BigInt)> = None;
    for key in allocation.keys() {
        let current = allocation.get(key).cloned().unwrap_or_else(BigInt::zero);
        if current <= BigInt::one() {
            continue;
        }
        let score = excess(key, allocation, target, total, size);
        let replace = match &best {
            None => true,
            Some((_, existing)) => score > existing.clone(),
        };
        if replace {
            best = Some((key.clone(), score));
        }
    }
    best.map(|(key, _)| key)
        .ok_or_else(|| VerificationError::Value("no donor stratum available".to_owned()))
}

fn min_excess_key(
    allocation: &BTreeMap<String, BigInt>,
    target: &BTreeMap<String, BigInt>,
    total: &BigInt,
    size: &BigInt,
) -> Option<String> {
    let mut best: Option<(String, BigInt)> = None;
    for key in allocation.keys() {
        let score = excess(key, allocation, target, total, size);
        let replace = match &best {
            None => true,
            Some((_, existing)) => score < existing.clone(),
        };
        if replace {
            best = Some((key.clone(), score));
        }
    }
    best.map(|(key, _)| key)
}

#[allow(clippy::too_many_arguments)]
fn rebalance(
    allocation: &mut BTreeMap<String, BigInt>,
    target_counts: &BTreeMap<String, BigInt>,
    missing: &[String],
    total: &BigInt,
    size: &BigInt,
    target_size: &BigInt,
    limit: &BigInt,
    spare: &mut BigInt,
) -> Result<bool> {
    for key in missing {
        if spare.is_positive() {
            *spare -= BigInt::one();
        } else {
            let source = donor(allocation, target_counts, total, size)?;
            if let Some(entry) = allocation.get_mut(&source) {
                *entry -= BigInt::one();
            }
        }
        if let Some(entry) = allocation.get_mut(key) {
            *entry += BigInt::one();
        }
    }
    while spare.is_positive() {
        let Some(key) = min_excess_key(allocation, target_counts, total, size) else {
            return Ok(false);
        };
        let current = excess(&key, allocation, target_counts, total, size);
        let negative = -current.clone();
        let quota = big_max_one(div_floor(&negative, total));
        let count = big_min(spare, &quota);
        if let Some(entry) = allocation.get_mut(&key) {
            *entry += &count;
        }
        *spare -= &count;
    }
    let mut current_gap = BigInt::zero();
    for key in allocation.keys() {
        let value = excess(key, allocation, target_counts, total, size);
        if value.is_positive() {
            current_gap += value;
        }
    }
    let mut gap = current_gap - limit;
    while gap.is_positive() {
        if size <= target_size {
            return Ok(false);
        }
        let source = donor(allocation, target_counts, total, size)?;
        let Some(destination) = min_excess_key(allocation, target_counts, total, size) else {
            return Ok(false);
        };
        let surplus = excess(&source, allocation, target_counts, total, size);
        let deficit_start = excess(&destination, allocation, target_counts, total, size);
        if surplus <= BigInt::zero() || deficit_start >= BigInt::zero() {
            return Ok(false);
        }
        let deficit = -deficit_start;
        let gain = big_min(total, &surplus) + big_min(total, &deficit) - total;
        if gain <= BigInt::zero() {
            return Ok(false);
        }
        let one = BigInt::one();
        let ceiling = div_floor(&(&gap + total - &one), total);
        let available = big_min(&div_floor(&surplus, total), &div_floor(&deficit, total));
        let count = big_max_one(big_min(&available, &ceiling));
        if let Some(entry) = allocation.get_mut(&source) {
            *entry -= &count;
        }
        if let Some(entry) = allocation.get_mut(&destination) {
            *entry += &count;
        }
        let change = &count * &gain;
        gap -= change;
    }
    Ok(true)
}

/// Check planned case counts against target traffic proportions.
pub fn screen(target: &Value, planned: &Value, max_distance_pct: i64) -> Result<Value> {
    let target_counts = validate_counts(target)?;
    let planned_counts = validate_counts(planned)?;
    let unobserved: Vec<String> = planned_counts
        .keys()
        .filter(|key| !target_counts.contains_key(*key))
        .cloned()
        .collect();
    let mut spare = BigInt::zero();
    for key in &unobserved {
        if let Some(count) = planned_counts.get(key) {
            spare += count;
        }
    }
    if !(0..=100).contains(&max_distance_pct) {
        return Err(VerificationError::Value(
            "expected integer distance percentage from 0 to 100".to_owned(),
        ));
    }
    let total: BigInt = target_counts.values().sum();
    let size: BigInt = planned_counts.values().sum();
    let mut allocation: BTreeMap<String, BigInt> = target_counts
        .keys()
        .map(|key| {
            (
                key.clone(),
                planned_counts
                    .get(key)
                    .cloned()
                    .unwrap_or_else(BigInt::zero),
            )
        })
        .collect();
    let missing: Vec<String> = target_counts
        .keys()
        .filter(|key| !planned_counts.contains_key(*key))
        .cloned()
        .collect();
    let mut positive_excess = BigInt::zero();
    for key in allocation.keys() {
        let value = excess(key, &allocation, &target_counts, &total, &size);
        if value.is_positive() {
            positive_excess += value;
        }
    }
    let distance = &spare * &total + positive_excess;
    let limit = BigInt::from(max_distance_pct) * &size * &total / BigInt::from(100);
    let denominator = &size * &total;
    let distance_ratio = BigRational::new(distance.clone(), denominator.clone());
    let hold = !missing.is_empty() || !unobserved.is_empty() || distance > limit;
    let mut report = Map::new();
    report.insert("hold".to_owned(), Value::Bool(hold));
    report.insert("missing".to_owned(), json!(missing));
    report.insert("unobserved".to_owned(), json!(unobserved));
    report.insert(
        "distance".to_owned(),
        json!(rational_to_f64(&distance_ratio)?),
    );
    report.insert("proposal".to_owned(), Value::Null);
    report.insert("replacements".to_owned(), Value::Null);
    let target_size = BigInt::from(target_counts.len());
    if size < target_size {
        return Ok(Value::Object(report));
    }
    if !rebalance(
        &mut allocation,
        &target_counts,
        &missing,
        &total,
        &size,
        &target_size,
        &limit,
        &mut spare,
    )? {
        return Ok(Value::Object(report));
    }
    let mut moves = BigInt::zero();
    let mut proposal = Map::new();
    for (key, count) in &allocation {
        let planned_count = planned_counts
            .get(key)
            .cloned()
            .unwrap_or_else(BigInt::zero);
        let extra = count.clone() - planned_count;
        if extra.is_positive() {
            moves += extra;
        }
        proposal.insert(key.clone(), bigint_value(count)?);
    }
    report.insert("proposal".to_owned(), Value::Object(proposal));
    report.insert("replacements".to_owned(), bigint_value(&moves)?);
    Ok(Value::Object(report))
}
