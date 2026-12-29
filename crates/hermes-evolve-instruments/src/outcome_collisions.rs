//! Compare which unequal-outcome pairs become indistinguishable, without enumerating pairs.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{has_content, invalid, is_digest_str, json_int, keys_equal};

/// One validated paired case row.
struct CaseRow {
    /// Distinct case identifier.
    outcome: String,
    /// Control observation digest.
    control: String,
    /// Candidate observation digest.
    candidate: String,
}

/// Validate paired case rows.
fn parse_cases(cases: &Value) -> Result<Vec<CaseRow>> {
    let message = "expected nonempty paired cases";
    let Some(items) = cases.as_array() else {
        return invalid(message);
    };
    if items.is_empty() {
        return invalid(message);
    }
    let mut seen = BTreeSet::new();
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
        let Some(object) = item.as_object() else {
            return invalid("expected exactly id, outcome, control and candidate");
        };
        if !keys_equal(object, &["id", "outcome", "control", "candidate"]) {
            return invalid("expected exactly id, outcome, control and candidate");
        }
        let values: Vec<Option<&Value>> = [
            object.get("id"),
            object.get("outcome"),
            object.get("control"),
            object.get("candidate"),
        ]
        .into_iter()
        .collect();
        let mut texts = Vec::with_capacity(4);
        let mut valid = true;
        for value in &values {
            match value.and_then(|found| found.as_str()) {
                Some(text) if has_content(text) => texts.push(text.to_owned()),
                _ => valid = false,
            }
        }
        if !valid {
            return invalid("expected nonempty strings and distinct case IDs");
        }
        let Some(id) = texts.first() else {
            return invalid("expected nonempty strings and distinct case IDs");
        };
        if !seen.insert(id.clone()) {
            return invalid("expected nonempty strings and distinct case IDs");
        }
        let Some(outcome) = texts.get(1) else {
            return invalid("expected nonempty strings and distinct case IDs");
        };
        let Some(control) = texts.get(2) else {
            return invalid("expected nonempty strings and distinct case IDs");
        };
        let Some(candidate) = texts.get(3) else {
            return invalid("expected nonempty strings and distinct case IDs");
        };
        if !is_digest_str(control) || !is_digest_str(candidate) {
            return invalid("expected lowercase observation SHA-256");
        }
        rows.push(CaseRow {
            outcome: outcome.clone(),
            control: control.clone(),
            candidate: candidate.clone(),
        });
    }
    Ok(rows)
}

/// Count unordered pairs that share a key but have different outcome labels.
fn count_pairs(cases: &[CaseRow], fields: &[u8]) -> Result<i128> {
    let mut groups: BTreeMap<Vec<String>, i128> = BTreeMap::new();
    let mut labels: BTreeMap<(Vec<String>, String), i128> = BTreeMap::new();
    let mut count = 0_i128;
    for case in cases {
        let mut key = Vec::with_capacity(fields.len());
        for field in fields {
            match field {
                0 => key.push(case.control.clone()),
                1 => key.push(case.candidate.clone()),
                _ => {}
            }
        }
        let label = (key.clone(), case.outcome.clone());
        let group_count = groups.get(&key).copied().unwrap_or(0);
        let label_count = labels.get(&label).copied().unwrap_or(0);
        count = count
            .checked_add(group_count - label_count)
            .ok_or_else(|| crate::error::InstrumentsError::Value("integer overflow".to_owned()))?;
        *groups.entry(key).or_insert(0) += 1;
        *labels.entry(label).or_insert(0) += 1;
    }
    Ok(count)
}

/// Compare observation collisions before and after a candidate change.
pub fn compare(cases: &Value) -> Result<Value> {
    let rows = parse_cases(cases)?;
    let different = count_pairs(&rows, &[])?;
    if different == 0 {
        return invalid("need at least two distinct outcomes");
    }
    let before = count_pairs(&rows, &[0])?;
    let after = count_pairs(&rows, &[1])?;
    let both = count_pairs(&rows, &[0, 1])?;
    let mut result = Map::new();
    result.insert(
        "decision".to_owned(),
        Value::String(if after != 0 { "hold" } else { "screen_only" }.to_owned()),
    );
    result.insert(
        "cases".to_owned(),
        json_int(i128::try_from(rows.len()).unwrap_or(i128::MAX))?,
    );
    result.insert("different_outcomes".to_owned(), json_int(different)?);
    result.insert("resolved".to_owned(), json_int(before - both)?);
    result.insert("introduced".to_owned(), json_int(after - both)?);
    result.insert("remaining".to_owned(), json_int(both)?);
    Ok(Value::Object(result))
}

/// Compare paired cases supplied in a JSON panel object.
pub fn compare_panel(panel: &Value) -> Result<Value> {
    let object = panel.as_object().ok_or_else(|| {
        crate::error::InstrumentsError::Value("expected nonempty paired cases".to_owned())
    })?;
    let cases = object.get("cases").ok_or_else(|| {
        crate::error::InstrumentsError::Value("expected nonempty paired cases".to_owned())
    })?;
    compare(cases)
}
