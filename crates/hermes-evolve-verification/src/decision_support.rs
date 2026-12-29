//! Check training support for a positive-outcome estimator without target labels.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::error::{Result, VerificationError};
use crate::json::is_sha256_str;

fn validate_rows(
    rows: &Value,
    labeled: bool,
    seen: &mut BTreeSet<String>,
) -> Result<Vec<(String, String, String, bool)>> {
    let Some(items) = rows.as_array().filter(|items| !items.is_empty()) else {
        return Err(VerificationError::Value(
            "expected nonempty decision lists".to_owned(),
        ));
    };
    let mut output = Vec::with_capacity(items.len());
    for row in items {
        let Some(object) = row.as_object() else {
            return Err(VerificationError::Value(
                "only training observations may have labels".to_owned(),
            ));
        };
        let expected_fields = if labeled { 4 } else { 3 };
        if object.len() != expected_fields
            || !object.contains_key("id")
            || !object.contains_key("family")
            || !object.contains_key("observation")
            || (labeled && !object.contains_key("verified"))
        {
            return Err(VerificationError::Value(
                "only training observations may have labels".to_owned(),
            ));
        }
        let Some(id) = object.get("id").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "expected distinct decision IDs and nonempty family IDs".to_owned(),
            ));
        };
        let Some(family) = object.get("family").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "expected distinct decision IDs and nonempty family IDs".to_owned(),
            ));
        };
        let Some(observation) = object.get("observation").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "expected distinct decision IDs and nonempty family IDs".to_owned(),
            ));
        };
        if id.is_empty()
            || family.is_empty()
            || id.trim() != id
            || family.trim() != family
            || !seen.insert(id.to_owned())
        {
            return Err(VerificationError::Value(
                "expected distinct decision IDs and nonempty family IDs".to_owned(),
            ));
        }
        if !is_sha256_str(observation) {
            return Err(VerificationError::Value(
                "expected lowercase observation SHA-256".to_owned(),
            ));
        }
        let verified = if labeled {
            let Some(Value::Bool(flag)) = object.get("verified") else {
                return Err(VerificationError::Value(
                    "expected boolean outcome".to_owned(),
                ));
            };
            *flag
        } else {
            false
        };
        output.push((
            id.to_owned(),
            family.to_owned(),
            observation.to_owned(),
            verified,
        ));
    }
    Ok(output)
}

/// Screen training support for positive outcomes across target decision rows.
pub fn screen(training: &Value, target: &Value, min_families: i64) -> Result<Value> {
    if min_families < 1 {
        return Err(VerificationError::Value(
            "expected a positive family threshold".to_owned(),
        ));
    }
    let mut seen = BTreeSet::new();
    let train_rows = validate_rows(training, true, &mut seen)?;
    let target_rows = validate_rows(target, false, &mut seen)?;
    let mut train_families = BTreeSet::new();
    let mut families: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut positives = BTreeSet::new();
    for (_, family, observation, verified) in &train_rows {
        train_families.insert(family.clone());
        families
            .entry(observation.clone())
            .or_default()
            .insert(family.clone());
        if *verified {
            positives.insert(observation.clone());
        }
    }
    let mut unseen = 0_u64;
    let mut sparse = 0_u64;
    let mut no_positive = 0_u64;
    let mut supported = 0_u64;
    let mut targets = BTreeSet::new();
    let mut observations = BTreeSet::new();
    let mut affected = BTreeSet::new();
    let min_families = usize::try_from(min_families).unwrap_or(usize::MAX);
    for (_, family, observation, _) in &target_rows {
        if train_families.contains(family) {
            return Err(VerificationError::Value(
                "training and target families overlap".to_owned(),
            ));
        }
        targets.insert(family.clone());
        observations.insert(observation.clone());
        let reason = match families.get(observation) {
            None => "unseen",
            Some(members) if members.len() < min_families => "sparse",
            Some(_) if !positives.contains(observation) => "no_positive",
            Some(_) => "supported",
        };
        match reason {
            "unseen" => unseen += 1,
            "sparse" => sparse += 1,
            "no_positive" => no_positive += 1,
            _ => supported += 1,
        }
        if reason != "supported" {
            affected.insert(family.clone());
        }
    }
    Ok(json!({
        "hold": !affected.is_empty(),
        "observations": observations.len(),
        "target_rows": target_rows.len(),
        "target_families": targets.len(),
        "affected_families": affected.len(),
        "unseen": unseen,
        "sparse": sparse,
        "no_positive": no_positive,
        "supported": supported,
    }))
}
