//! Fixed-panel feasibility screening for partial candidate panels.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use serde_json::{Value, json};

use crate::decimal::Decimal;
use crate::error::{Result, VerificationError};
use crate::json::strict_i64;

pub(crate) fn settings(model: &str, provider: &str, min_saving_pct: i64) -> Result<()> {
    if model.trim().is_empty() {
        return Err(VerificationError::Value("expected one model".to_owned()));
    }
    if provider.trim().is_empty() {
        return Err(VerificationError::Value("expected one provider".to_owned()));
    }
    if !(0..=100).contains(&min_saving_pct) {
        return Err(VerificationError::Value(
            "expected integer saving percentage from 0 to 100".to_owned(),
        ));
    }
    Ok(())
}

fn rational_from_int(value: &Value) -> Option<BigRational> {
    let number = value.as_number()?;
    if let Some(unsigned) = number.as_u64() {
        return Some(BigRational::from_integer(BigInt::from(unsigned)));
    }
    number
        .as_i64()
        .map(|signed| BigRational::from_integer(BigInt::from(signed)))
}

fn receipt_cost(row: &Value) -> Result<BigRational> {
    let Some(value) = row.get("cost") else {
        return Err(VerificationError::Value(
            "expected finite nonnegative decimal cost".to_owned(),
        ));
    };
    if let Some(rational) = rational_from_int(value) {
        if rational < BigRational::zero() {
            return Err(VerificationError::Value(
                "expected finite nonnegative decimal cost".to_owned(),
            ));
        }
        return Ok(rational);
    }
    if crate::json::decimal_lexeme(value).is_none() {
        return Err(VerificationError::Value(
            "expected finite nonnegative decimal cost".to_owned(),
        ));
    }
    let Some(decimal) = Decimal::from_value(value) else {
        return Err(VerificationError::Value(
            "expected finite nonnegative decimal cost".to_owned(),
        ));
    };
    if decimal.is_negative() {
        return Err(VerificationError::Value(
            "expected finite nonnegative decimal cost".to_owned(),
        ));
    }
    if !decimal.within_precision() {
        return Err(VerificationError::Value(
            "unsupported receipt precision".to_owned(),
        ));
    }
    decimal
        .to_rational()
        .ok_or_else(|| VerificationError::Value("unsupported receipt precision".to_owned()))
}

fn strict_nonnegative(value: Option<&Value>) -> Option<u64> {
    let value = value?;
    value.as_number().and_then(serde_json::Number::as_u64)
}

pub(crate) fn measure_arm(
    arm: &Value,
    model: &str,
    provider: &str,
    seen: &mut BTreeSet<String>,
) -> Result<(BigRational, BTreeSet<String>)> {
    let Some(cases) = arm.as_object() else {
        return Err(VerificationError::Value(
            "expected a mapping of receipts".to_owned(),
        ));
    };
    let mut paid = BigRational::zero();
    let mut verified = BTreeSet::new();
    for (key, case) in cases {
        let Some(case_object) = case.as_object() else {
            return Err(VerificationError::Value(
                "expected boolean verdict and receipts".to_owned(),
            ));
        };
        let expected_keys = case_object.len() == 2
            && case_object.contains_key("verified")
            && case_object.contains_key("receipts");
        let Some(Value::Bool(passed)) = case_object.get("verified") else {
            return Err(VerificationError::Value(
                "expected boolean verdict and receipts".to_owned(),
            ));
        };
        if !expected_keys {
            return Err(VerificationError::Value(
                "expected boolean verdict and receipts".to_owned(),
            ));
        }
        if *passed {
            verified.insert(key.clone());
        }
        let Some(rows) = case_object.get("receipts").and_then(Value::as_array) else {
            return Err(VerificationError::Value(
                "each attempt needs an ID and at least one receipt".to_owned(),
            ));
        };
        if key.trim().is_empty() || rows.is_empty() {
            return Err(VerificationError::Value(
                "each attempt needs an ID and at least one receipt".to_owned(),
            ));
        }
        for row in rows {
            let Some(row_object) = row.as_object() else {
                return Err(VerificationError::Value(
                    "missing or mismatched request model".to_owned(),
                ));
            };
            let model_ok = matches!(
                row_object.get("models"),
                Some(Value::Array(items)) if items.len() == 1 && items[0].as_str() == Some(model)
            );
            if !model_ok {
                return Err(VerificationError::Value(
                    "missing or mismatched request model".to_owned(),
                ));
            }
            let rid = row.get("id").and_then(Value::as_str);
            let provider_ok = row.get("provider").and_then(Value::as_str) == Some(provider);
            let Some(rid) = rid.filter(|text| !text.trim().is_empty()) else {
                return Err(VerificationError::Value(
                    "missing, duplicate or mismatched receipt".to_owned(),
                ));
            };
            if !provider_ok || seen.contains(rid) {
                return Err(VerificationError::Value(
                    "missing, duplicate or mismatched receipt".to_owned(),
                ));
            }
            seen.insert(rid.to_owned());
            let cost = receipt_cost(row)?;
            paid += cost;
            validate_cache(row, row_object)?;
        }
    }
    Ok((paid, verified))
}

fn validate_cache(row: &Value, row_object: &serde_json::Map<String, Value>) -> Result<()> {
    let empty = Value::Object(serde_json::Map::new());
    let cache = row_object.get("cache").unwrap_or(&empty);
    let Some(cache) = cache.as_object() else {
        return Err(VerificationError::Value("invalid cache details".to_owned()));
    };
    let reads = cache
        .get("cached_tokens")
        .map_or(Some(0_u64), |value| strict_nonnegative(Some(value)));
    let writes = cache
        .get("cache_write_tokens")
        .map_or(Some(0_u64), |value| strict_nonnegative(Some(value)));
    let prompt = strict_nonnegative(row.get("prompt"));
    let output = strict_nonnegative(row.get("output"));
    let (Some(reads), Some(writes), Some(prompt), Some(output)) = (reads, writes, prompt, output)
    else {
        return Err(VerificationError::Value("invalid token counts".to_owned()));
    };
    let _ = output;
    if u128::from(reads) + u128::from(writes) > u128::from(prompt) {
        return Err(VerificationError::Value("invalid token counts".to_owned()));
    }
    Ok(())
}

fn decide(
    baseline: &BigRational,
    passes: &BTreeSet<String>,
    spent: &BigRational,
    wins: &BTreeSet<String>,
    candidate_keys: &BTreeSet<String>,
    total: usize,
    min_saving_pct: i64,
) -> Result<Value> {
    if passes.is_empty() || baseline.is_zero() {
        return Err(VerificationError::Value(
            "need positive control spend and verified successes".to_owned(),
        ));
    }
    let remaining = total.saturating_sub(candidate_keys.len());
    let lost: Vec<String> = passes
        .intersection(candidate_keys)
        .filter(|key| !wins.contains(*key))
        .cloned()
        .collect();
    let decision = if lost.is_empty() {
        let lhs = spent
            * BigRational::from_integer(BigInt::from(
                u64::try_from(passes.len()).unwrap_or(u64::MAX),
            ))
            * BigRational::from_integer(BigInt::from(100_u64));
        let remaining_factor = wins.len().saturating_add(remaining);
        let rhs = baseline
            * BigRational::from_integer(BigInt::from(
                u64::try_from(100 - min_saving_pct).unwrap_or(0),
            ))
            * BigRational::from_integer(BigInt::from(
                u64::try_from(remaining_factor).unwrap_or(u64::MAX),
            ));
        if lhs > rhs {
            "stop_cost"
        } else if remaining > 0 {
            "continue"
        } else {
            "met"
        }
    } else {
        "stop_regression"
    };
    Ok(json!({
        "decision": decision,
        "remaining": remaining,
        "lost": lost,
        "control_verified": passes.len(),
        "candidate_verified": wins.len(),
    }))
}

/// Screen whether a partial candidate panel can still meet a cost target.
pub fn screen(
    model: &str,
    provider: &str,
    control: &Value,
    candidate: &Value,
    min_saving_pct: i64,
) -> Result<Value> {
    settings(model, provider, min_saving_pct)?;
    let (Some(control_map), Some(candidate_map)) = (control.as_object(), candidate.as_object())
    else {
        return Err(VerificationError::Value(
            "candidate must be a subset of the control panel".to_owned(),
        ));
    };
    if !candidate_map
        .keys()
        .all(|key| control_map.contains_key(key))
    {
        return Err(VerificationError::Value(
            "candidate must be a subset of the control panel".to_owned(),
        ));
    }
    let mut seen = BTreeSet::new();
    let (baseline, passes) = measure_arm(control, model, provider, &mut seen)?;
    let (spent, wins) = measure_arm(candidate, model, provider, &mut seen)?;
    let candidate_keys: BTreeSet<String> = candidate_map.keys().cloned().collect();
    decide(
        &baseline,
        &passes,
        &spent,
        &wins,
        &candidate_keys,
        control_map.len(),
        min_saving_pct,
    )
}

fn validate_names(value: Option<&Value>) -> Result<Vec<String>> {
    let Some(items) = value.and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "expected unique nonempty names".to_owned(),
        ));
    };
    if items.is_empty() {
        return Err(VerificationError::Value(
            "expected unique nonempty names".to_owned(),
        ));
    }
    let mut names = BTreeSet::new();
    let mut output = Vec::with_capacity(items.len());
    for item in items {
        let Some(name) = item.as_str() else {
            return Err(VerificationError::Value(
                "expected unique nonempty names".to_owned(),
            ));
        };
        if name.is_empty() || name.trim() != name || !names.insert(name.to_owned()) {
            return Err(VerificationError::Value(
                "expected unique nonempty names".to_owned(),
            ));
        }
        output.push(name.to_owned());
    }
    Ok(output)
}

fn progress(
    control: &Value,
    candidate: &Value,
    baseline: &BigRational,
    passes: &BTreeSet<String>,
    spent: &BigRational,
    wins: &BTreeSet<String>,
    total: usize,
    target: i64,
) -> Result<String> {
    let control_len = control.as_object().map_or(0, serde_json::Map::len);
    let candidate_len = candidate.as_object().map_or(0, serde_json::Map::len);
    if control_len == total {
        let candidate_map = candidate
            .as_object()
            .ok_or_else(|| VerificationError::Value("unexpected arm or task".to_owned()))?;
        let keys: BTreeSet<String> = candidate_map.keys().cloned().collect();
        let decision = decide(baseline, passes, spent, wins, &keys, total, target)?;
        let text = decision
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or("continue");
        return Ok(text.to_owned());
    }
    let candidate_keys: BTreeSet<&str> = candidate
        .as_object()
        .map_or_default(|object| object.keys().map(String::as_str).collect());
    if passes
        .iter()
        .any(|key| candidate_keys.contains(key.as_str()) && !wins.contains(key))
    {
        return Ok("stop_regression".to_owned());
    }
    if control_len > 0 || candidate_len > 0 {
        Ok("continue".to_owned())
    } else {
        Ok("unrun".to_owned())
    }
}

/// Screen a candidate required to pass across every planned model.
pub fn all_routes(plan: &Value, evidence: &Value, commitment: &str) -> Result<Value> {
    let plan_object = plan
        .as_object()
        .ok_or_else(|| VerificationError::Value("invalid all-routes plan".to_owned()))?;
    if plan_object.len() != 4
        || !plan_object.contains_key("provider")
        || !plan_object.contains_key("models")
        || !plan_object.contains_key("tasks")
        || !plan_object.contains_key("min_saving_pct")
    {
        return Err(VerificationError::Value(
            "invalid all-routes plan".to_owned(),
        ));
    }
    let models = validate_names(plan.get("models"))?;
    let tasks = validate_names(plan.get("tasks"))?;
    let evidence_object = evidence
        .as_object()
        .ok_or_else(|| VerificationError::Value("expected all planned models".to_owned()))?;
    let observed = evidence_object.get("observed").and_then(Value::as_object);
    let commitment_ok =
        evidence_object.get("commitment").and_then(Value::as_str) == Some(commitment);
    let Some(observed) = observed else {
        return Err(VerificationError::Value(
            "expected all planned models".to_owned(),
        ));
    };
    if !commitment_ok
        || evidence_object.len() != 2
        || !evidence_object.contains_key("commitment")
        || models.len() < 2
        || observed.len() != models.len()
        || !models.iter().all(|model| observed.contains_key(model))
    {
        return Err(VerificationError::Value(
            "expected all planned models".to_owned(),
        ));
    }
    let provider = plan
        .get("provider")
        .and_then(Value::as_str)
        .ok_or_else(|| VerificationError::Value("expected one provider".to_owned()))?;
    let target = plan
        .get("min_saving_pct")
        .and_then(strict_i64)
        .ok_or_else(|| {
            VerificationError::Value("expected integer saving percentage from 0 to 100".to_owned())
        })?;
    let task_set: BTreeSet<&str> = tasks.iter().map(String::as_str).collect();
    let mut seen = BTreeSet::new();
    let mut routes: BTreeMap<String, String> = BTreeMap::new();
    for (model, arms) in observed {
        settings(model, provider, target)?;
        let Some(arms_object) = arms.as_object() else {
            return Err(VerificationError::Value(
                "unexpected arm or task".to_owned(),
            ));
        };
        let arm_keys_ok = arms_object.len() == 2
            && arms_object.contains_key("control")
            && arms_object.contains_key("candidate");
        if !arm_keys_ok {
            return Err(VerificationError::Value(
                "unexpected arm or task".to_owned(),
            ));
        }
        for arm in arms_object.values() {
            let Some(arm_entries) = arm.as_object() else {
                return Err(VerificationError::Value(
                    "unexpected arm or task".to_owned(),
                ));
            };
            if !arm_entries
                .keys()
                .all(|task| task_set.contains(task.as_str()))
            {
                return Err(VerificationError::Value(
                    "unexpected arm or task".to_owned(),
                ));
            }
        }
        let control = arms_object.get("control").cloned().unwrap_or(Value::Null);
        let candidate = arms_object.get("candidate").cloned().unwrap_or(Value::Null);
        let (baseline, passes) = measure_arm(&control, model, provider, &mut seen)?;
        let (spent, wins) = measure_arm(&candidate, model, provider, &mut seen)?;
        let status = progress(
            &control,
            &candidate,
            &baseline,
            &passes,
            &spent,
            &wins,
            tasks.len(),
            target,
        )?;
        routes.insert(model.clone(), status);
    }
    let decision = if routes.values().any(|status| status.starts_with("stop_")) {
        "stop_joint"
    } else if routes.values().all(|status| status == "met") {
        "met"
    } else {
        "continue"
    };
    let route_values: serde_json::Map<String, Value> = routes
        .into_iter()
        .map(|(model, status)| (model, Value::String(status)))
        .collect();
    Ok(json!({"decision": decision, "routes": route_values}))
}
