//! Bound a shortlist's success advantage without dropping ungraded proposals.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{fraction_string, truthy};

fn plan_weights(plan_object: &Map<String, Value>) -> Result<BTreeMap<String, BigRational>> {
    let decision_count = BigRational::from_integer(BigInt::from(plan_object.len()));
    let mut weights: BTreeMap<String, BigRational> = BTreeMap::new();
    for (group, roster_value) in plan_object {
        if group.trim().is_empty() {
            return Err(VerificationError::Value(
                "each decision needs at least one selected proposal".to_owned(),
            ));
        }
        let Some(roster) = roster_value.as_object() else {
            return Err(VerificationError::Value(
                "each decision needs at least one selected proposal".to_owned(),
            ));
        };
        if !roster.values().any(truthy) {
            return Err(VerificationError::Value(
                "each decision needs at least one selected proposal".to_owned(),
            ));
        }
        let mut selected = 0_u64;
        for (key, pick) in roster {
            if key.trim().is_empty() || weights.contains_key(key) {
                return Err(VerificationError::Value(
                    "expected globally unique proposal IDs and boolean selections".to_owned(),
                ));
            }
            let Value::Bool(chosen) = pick else {
                return Err(VerificationError::Value(
                    "expected globally unique proposal IDs and boolean selections".to_owned(),
                ));
            };
            if *chosen {
                selected += 1;
            }
        }
        let roster_count = BigRational::from_integer(BigInt::from(roster.len()));
        let selected_count = BigRational::from_integer(BigInt::from(selected));
        let uniform = BigRational::from_integer(BigInt::from(1)) / roster_count;
        for (key, pick) in roster {
            let Value::Bool(chosen) = pick else {
                return Err(VerificationError::Value(
                    "expected globally unique proposal IDs and boolean selections".to_owned(),
                ));
            };
            let share = if *chosen {
                BigRational::from_integer(BigInt::from(1)) / selected_count.clone()
            } else {
                BigRational::zero()
            };
            weights.insert(
                key.clone(),
                (share - uniform.clone()) / decision_count.clone(),
            );
        }
    }
    Ok(weights)
}

fn next_choice(
    weights: &BTreeMap<String, BigRational>,
    observed: &Map<String, Value>,
) -> Option<(String, BigRational)> {
    let mut best: Option<(String, BigRational)> = None;
    for (key, weight) in weights {
        if observed.contains_key(key) {
            continue;
        }
        let magnitude = weight.abs();
        let replace = best
            .as_ref()
            .is_none_or(|(_, current)| magnitude > current.clone());
        if replace {
            best = Some((key.clone(), magnitude));
        }
    }
    best
}

/// Bound the advantage of a selection policy over a uniform policy.
pub fn bounds(plan: &Value, observed: &Value, suggest: bool) -> Result<Value> {
    let Some(plan_object) = plan.as_object().filter(|object| !object.is_empty()) else {
        return Err(VerificationError::Value(
            "expected a nonempty roster and an outcome map".to_owned(),
        ));
    };
    let Some(observed_object) = observed.as_object() else {
        return Err(VerificationError::Value(
            "expected a nonempty roster and an outcome map".to_owned(),
        ));
    };
    let weights = plan_weights(plan_object)?;
    for (key, value) in observed_object {
        if !weights.contains_key(key) || !value.is_boolean() {
            return Err(VerificationError::Value(
                "expected boolean outcomes for planned proposals only".to_owned(),
            ));
        }
    }
    let mut known = BigRational::zero();
    for (key, passed) in observed_object {
        if passed == &Value::Bool(true)
            && let Some(weight) = weights.get(key)
        {
            known += weight.clone();
        }
    }
    let mut missing: Vec<BigRational> = Vec::new();
    for (key, weight) in &weights {
        if !observed_object.contains_key(key) {
            missing.push(weight.clone());
        }
    }
    let mut lower = known.clone();
    let mut upper = known;
    for weight in &missing {
        if weight.is_negative() {
            lower += weight.clone();
        } else if weight.is_positive() {
            upper += weight.clone();
        }
    }
    let mut result = Map::new();
    result.insert("decisions".to_owned(), json!(plan_object.len()));
    result.insert("proposals".to_owned(), json!(weights.len()));
    result.insert("unknown".to_owned(), json!(missing.len()));
    result.insert("lower".to_owned(), Value::String(fraction_string(&lower)));
    result.insert("upper".to_owned(), Value::String(fraction_string(&upper)));
    result.insert("hold".to_owned(), Value::Bool(lower <= BigRational::zero()));
    if suggest {
        let choice = if lower <= BigRational::zero() && upper > BigRational::zero() {
            next_choice(&weights, observed_object)
        } else {
            None
        };
        let width_drop = choice.as_ref().map_or_else(
            || "0".to_owned(),
            |(_, magnitude)| fraction_string(magnitude),
        );
        let next_value = choice
            .as_ref()
            .map_or(Value::Null, |(key, _)| Value::String(key.clone()));
        result.insert("next".to_owned(), next_value);
        result.insert("width_drop".to_owned(), Value::String(width_drop));
    }
    Ok(Value::Object(result))
}
