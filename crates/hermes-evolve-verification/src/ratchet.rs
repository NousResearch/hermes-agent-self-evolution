//! Compare trusted per-case behavior checks against a pinned baseline.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::error::{Result, VerificationError};
use crate::json::parse_unique;

fn is_name(value: &Value) -> bool {
    value.as_str().is_some_and(|text| !text.trim().is_empty())
}

fn parse_checks(row: &Value, fields: &[&str]) -> Result<BTreeMap<String, bool>> {
    let object = row
        .as_object()
        .ok_or_else(|| VerificationError::Value("unexpected fields".to_owned()))?;
    if object.len() != fields.len() || !fields.iter().all(|field| object.contains_key(*field)) {
        return Err(VerificationError::Value("unexpected fields".to_owned()));
    }
    let Some(checks) = object.get("checks").and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "expected named boolean checks".to_owned(),
        ));
    };
    if checks.is_empty() {
        return Err(VerificationError::Value(
            "expected named boolean checks".to_owned(),
        ));
    }
    let mut output = BTreeMap::new();
    for (key, value) in checks {
        let Value::Bool(passed) = value else {
            return Err(VerificationError::Value(
                "expected named boolean checks".to_owned(),
            ));
        };
        if key.trim().is_empty() {
            return Err(VerificationError::Value(
                "expected named boolean checks".to_owned(),
            ));
        }
        output.insert(key.clone(), *passed);
    }
    Ok(output)
}

fn required_checks(plan: &Value, before: &BTreeMap<String, bool>) -> Result<Vec<String>> {
    let Some(required) = plan.get("required").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "invalid required checks".to_owned(),
        ));
    };
    let mut seen = BTreeSet::new();
    let mut output = Vec::with_capacity(required.len());
    for item in required {
        if !is_name(item) {
            return Err(VerificationError::Value(
                "invalid required checks".to_owned(),
            ));
        }
        let Some(name) = item.as_str() else {
            return Err(VerificationError::Value(
                "invalid required checks".to_owned(),
            ));
        };
        if !seen.insert(name.to_owned()) || !before.contains_key(name) {
            return Err(VerificationError::Value(
                "invalid required checks".to_owned(),
            ));
        }
        output.push(name.to_owned());
    }
    Ok(output)
}

/// Compare a pinned baseline plan against candidate evidence.
pub fn compare(plan_bytes: &[u8], evidence_bytes: &[u8], commitment: &str) -> Result<Value> {
    if hex::encode(Sha256::digest(plan_bytes)) != commitment {
        return Err(VerificationError::Value(
            "baseline commitment mismatch".to_owned(),
        ));
    }
    let plan_text = std::str::from_utf8(plan_bytes)
        .map_err(|_| VerificationError::Value("invalid plan JSON".to_owned()))?;
    let evidence_text = std::str::from_utf8(evidence_bytes)
        .map_err(|_| VerificationError::Value("invalid evidence JSON".to_owned()))?;
    let plan = parse_unique(plan_text)?;
    let row = parse_unique(evidence_text)?;
    let before = parse_checks(&plan, &["suite", "baseline", "required", "checks"])?;
    let after = parse_checks(&row, &["candidate", "commitment", "checks"])?;
    let row_commitment = row.get("commitment").and_then(Value::as_str);
    let same_checks =
        before.len() == after.len() && before.keys().all(|name| after.contains_key(name));
    if row_commitment != Some(commitment) || !same_checks {
        return Err(VerificationError::Value(
            "evidence does not match plan".to_owned(),
        ));
    }
    for key in ["suite", "baseline"] {
        if !plan.get(key).is_some_and(is_name) {
            return Err(VerificationError::Value("missing identity".to_owned()));
        }
    }
    if !row.get("candidate").is_some_and(is_name) {
        return Err(VerificationError::Value("missing identity".to_owned()));
    }
    let required = required_checks(&plan, &before)?;
    let mut gained = Vec::new();
    let mut lost = Vec::new();
    for (name, passed_before) in &before {
        let passed_after = after.get(name).copied().unwrap_or(false);
        if !passed_before && passed_after {
            gained.push(name.clone());
        }
        if *passed_before && !passed_after {
            lost.push(name.clone());
        }
    }
    let mut unmet: Vec<String> = required
        .into_iter()
        .filter(|name| !after.get(name).copied().unwrap_or(false))
        .collect();
    gained.sort();
    lost.sort();
    unmet.sort();
    let improved = !gained.is_empty() && lost.is_empty() && unmet.is_empty();
    let suite = plan
        .get("suite")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let baseline = plan
        .get("baseline")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let candidate = row
        .get("candidate")
        .and_then(Value::as_str)
        .unwrap_or_default();
    Ok(json!({
        "commitment": commitment,
        "suite": suite,
        "baseline": baseline,
        "candidate": candidate,
        "gained": gained,
        "lost": lost,
        "unmet": unmet,
        "improved": improved,
    }))
}
