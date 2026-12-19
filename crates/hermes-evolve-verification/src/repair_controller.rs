//! Host-side retry policy for bounded repair attempts.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};

fn finish(source: &str, spent: i64, ledger: &[Value], reason: &str) -> Value {
    json!({
        "source": source,
        "spent": spent,
        "ledger": ledger,
        "stop": reason,
    })
}

fn failures(
    grade: Option<(String, BTreeMap<String, bool>)>,
    expected_source: &str,
    cases: &BTreeSet<String>,
) -> Option<BTreeSet<String>> {
    let (tested, results) = grade?;
    if tested != expected_source
        || results.len() != cases.len()
        || !cases.iter().all(|case| results.contains_key(case))
    {
        return None;
    }
    Some(
        cases
            .iter()
            .filter(|case| !results.get(*case).copied().unwrap_or(false))
            .cloned()
            .collect(),
    )
}

fn valid_charge(cost: i64) -> Result<i64> {
    if cost < 0 {
        return Err(VerificationError::Value(
            "missing or invalid charge; reconcile before resuming".to_owned(),
        ));
    }
    Ok(cost)
}

/// Advance only on a strict subset of remaining failures, never on counts alone.
#[allow(clippy::too_many_arguments)]
pub fn run<V, E, P, I, S>(
    source: &str,
    cases: I,
    mut verify: V,
    mut evidence: E,
    mut propose: P,
    budget: i64,
    reserve: i64,
    attempts: i64,
) -> Result<Value>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    V: FnMut(&str) -> Option<(String, BTreeMap<String, bool>)>,
    E: FnMut(&str) -> Option<Value>,
    P: FnMut(&str, &Value) -> (Option<String>, i64),
{
    if budget <= 0 || reserve <= 0 || attempts <= 0 {
        return Err(VerificationError::Value(
            "expected positive integer limits".to_owned(),
        ));
    }
    let case_set: BTreeSet<String> = cases
        .into_iter()
        .map(|case| case.as_ref().to_owned())
        .collect();
    if case_set.is_empty() || source.is_empty() {
        return Err(VerificationError::Value(
            "missing contract or checkpoint".to_owned(),
        ));
    }
    let mut ledger: Vec<Value> = Vec::new();
    let mut spent = 0_i64;
    let mut current_source = source.to_owned();
    let initial = failures(verify(&current_source), &current_source, &case_set);
    let Some(mut failed) = initial else {
        return Ok(finish(source, spent, &ledger, "unverified"));
    };
    while !failed.is_empty() {
        if i64::try_from(ledger.len()).unwrap_or(i64::MAX) >= attempts {
            return Ok(finish(&current_source, spent, &ledger, "attempts"));
        }
        if i128::from(spent) + i128::from(reserve) > i128::from(budget) {
            return Ok(finish(&current_source, spent, &ledger, "budget"));
        }
        let Some(example) = evidence(&current_source) else {
            return Ok(finish(&current_source, spent, &ledger, "no_evidence"));
        };
        let (candidate, cost) = propose(&current_source, &example);
        let cost = valid_charge(cost)?;
        spent = spent
            .checked_add(cost)
            .ok_or_else(|| VerificationError::Value("charge overflow".to_owned()))?;
        let mut row = Map::new();
        row.insert("parent".to_owned(), Value::String(current_source.clone()));
        row.insert(
            "candidate".to_owned(),
            candidate.clone().map_or(Value::Null, Value::String),
        );
        row.insert("cost".to_owned(), json!(cost));
        row.insert("decision".to_owned(), Value::String("invalid".to_owned()));
        if cost > reserve {
            row.insert("decision".to_owned(), Value::String("overrun".to_owned()));
            ledger.push(Value::Object(row));
            return Ok(finish(&current_source, spent, &ledger, "overrun"));
        }
        let Some(candidate) = candidate.filter(|candidate| !candidate.is_empty()) else {
            ledger.push(Value::Object(row));
            continue;
        };
        let remaining = failures(verify(&candidate), &candidate, &case_set);
        let Some(remaining) = remaining else {
            row.insert(
                "decision".to_owned(),
                Value::String("unverified".to_owned()),
            );
            ledger.push(Value::Object(row));
            return Ok(finish(&current_source, spent, &ledger, "unverified"));
        };
        let fixed = failed.difference(&remaining).count();
        let lost = remaining.difference(&failed).count();
        row.insert("fixed".to_owned(), json!(fixed));
        row.insert("lost".to_owned(), json!(lost));
        let decision = if remaining == failed {
            "unchanged"
        } else if remaining.is_subset(&failed) {
            "advance"
        } else {
            "regression"
        };
        row.insert("decision".to_owned(), Value::String(decision.to_owned()));
        ledger.push(Value::Object(row));
        if decision == "advance" {
            current_source = candidate;
            failed = remaining;
        }
    }
    Ok(finish(&current_source, spent, &ledger, "passed"))
}
