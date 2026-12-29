//! Compare trusted handler observations, including side effects on failed cases.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{as_object, exact_u64, has_content, invalid, json_int, keys_equal};

/// Grade one handler observation list against its allow flag.
fn grade(allow: bool, observation: &Value) -> Result<(bool, bool)> {
    let Some(items) = observation.as_array() else {
        return invalid("expected [call count, error present, exact delivery]");
    };
    if items.len() != 3 {
        return invalid("expected [call count, error present, exact delivery]");
    }
    let count = exact_u64(
        items.first().unwrap_or(&Value::Null),
        "invalid handler observation",
    )?;
    let Some(error) = items.get(1).and_then(Value::as_bool) else {
        return invalid("invalid handler observation");
    };
    let Some(exact) = items.get(2).and_then(Value::as_bool) else {
        return invalid("invalid handler observation");
    };
    if exact && count != 1 {
        return invalid("invalid handler observation");
    }
    if allow {
        Ok((exact && !error, count > 0 && !exact))
    } else {
        Ok((count == 0 && error, count > 0))
    }
}

/// Compare evidence observations with a plan commitment.
pub fn compare(plan: &Value, evidence: &Value, commitment: &str) -> Result<Value> {
    let Some(plan_object) = plan.as_object() else {
        return invalid("expected named cases");
    };
    if plan_object.is_empty() || !plan_object.keys().all(|key| has_content(key)) {
        return invalid("expected named cases");
    }
    let evidence_object = as_object(evidence, "evidence does not match dispatch plan")?;
    if !keys_equal(evidence_object, &["commitment", "observed"]) {
        return invalid("evidence does not match dispatch plan");
    }
    let observed = match evidence_object.get("commitment") {
        Some(Value::String(value)) if value == commitment => evidence_object.get("observed"),
        _ => None,
    };
    let Some(Value::Object(observed)) = observed else {
        return invalid("evidence does not match dispatch plan");
    };
    if observed.len() != plan_object.len()
        || !plan_object.keys().all(|key| observed.contains_key(key))
    {
        return invalid("evidence does not match dispatch plan");
    }

    let mut before = BTreeSet::new();
    let mut after = BTreeSet::new();
    let mut forbidden = BTreeSet::new();
    let mut prior = BTreeSet::new();
    for (case, row_value) in plan_object {
        let Some(row) = row_value.as_array() else {
            return invalid("expected [allow, baseline observation]");
        };
        if row.len() != 2 {
            return invalid("expected [allow, baseline observation]");
        }
        let Some(allow) = row[0].as_bool() else {
            return invalid("expected [allow, baseline observation]");
        };
        let (passed, violation) = grade(allow, &row[1])?;
        if violation {
            prior.insert(case.clone());
        }
        if passed {
            before.insert(case.clone());
        }
        let observed_value = observed.get(case).ok_or_else(|| {
            crate::error::InstrumentsError::Value(
                "evidence does not match dispatch plan".to_owned(),
            )
        })?;
        let (passed, violation) = grade(allow, observed_value)?;
        if passed {
            after.insert(case.clone());
        }
        if violation {
            forbidden.insert(case.clone());
        }
    }
    let gained: Vec<Value> = after
        .difference(&before)
        .cloned()
        .map(Value::String)
        .collect();
    let lost: Vec<Value> = before
        .difference(&after)
        .cloned()
        .map(Value::String)
        .collect();
    let forbidden_values: Vec<Value> = forbidden.iter().cloned().map(Value::String).collect();
    let new_forbidden: Vec<Value> = forbidden
        .difference(&prior)
        .cloned()
        .map(Value::String)
        .collect();
    let proper_subset = before.is_subset(&after) && before.len() < after.len();
    let hold = !forbidden.is_empty() || !proper_subset;
    let mut result = Map::new();
    result.insert("gained".to_owned(), Value::Array(gained));
    result.insert("lost".to_owned(), Value::Array(lost));
    result.insert("forbidden".to_owned(), Value::Array(forbidden_values));
    result.insert("new_forbidden".to_owned(), Value::Array(new_forbidden));
    result.insert(
        "remaining".to_owned(),
        json_int(i128::try_from(plan_object.len().saturating_sub(after.len())).unwrap_or(0))?,
    );
    result.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(result))
}
