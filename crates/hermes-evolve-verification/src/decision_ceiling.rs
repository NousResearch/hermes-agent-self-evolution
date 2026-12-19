//! Optimistic in-panel bound for a policy seeing only the supplied observation.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, strict_i64};

#[derive(Clone, Debug)]
struct Case {
    id: String,
    observation: String,
    accepts: BTreeSet<String>,
}

fn shape(value: &Value) -> &'static str {
    match value {
        Value::Bool(true) => "True",
        Value::Bool(false) => "False",
        Value::String(text) => {
            if text.is_empty() {
                "str:empty"
            } else {
                "str:filled"
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                "list:empty"
            } else {
                "list:filled"
            }
        }
        Value::Object(object) => {
            if object.is_empty() {
                "dict:empty"
            } else {
                "dict:filled"
            }
        }
        Value::Null => "NoneType",
        Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                "int"
            } else {
                "float"
            }
        }
    }
}

/// Project varying top-level JSON shapes without consulting labels.
pub fn discover(records: &Value) -> Result<Value> {
    let Some(record_object) = records.as_object() else {
        return Err(VerificationError::Value(
            "expected 1–512 records".to_owned(),
        ));
    };
    if record_object.is_empty() || record_object.len() > 512 {
        return Err(VerificationError::Value(
            "expected 1–512 records".to_owned(),
        ));
    }
    let mut fields: BTreeSet<String> = BTreeSet::new();
    for row in record_object.values() {
        let Some(object) = row.as_object() else {
            return Err(VerificationError::Value(
                "expected objects with nonblank field names".to_owned(),
            ));
        };
        if !object.keys().all(|key| !key.trim().is_empty()) {
            return Err(VerificationError::Value(
                "expected objects with nonblank field names".to_owned(),
            ));
        }
        fields.extend(object.keys().cloned());
        if fields.len() > 128 {
            return Err(VerificationError::Value("too many input fields".to_owned()));
        }
    }
    let mut context: BTreeMap<String, Map<String, Value>> = record_object
        .keys()
        .map(|key| (key.clone(), Map::new()))
        .collect();
    for field in &fields {
        let mut column: BTreeMap<String, &'static str> = BTreeMap::new();
        for (key, row) in record_object {
            let value = match row.get(field) {
                Some(value) => shape(value),
                None => "absent",
            };
            column.insert(key.clone(), value);
        }
        let distinct: BTreeSet<&str> = column.values().copied().collect();
        if distinct.len() > 1 {
            for (key, value) in column {
                if let Some(entry) = context.get_mut(&key) {
                    entry.insert(field.clone(), Value::String(value.to_owned()));
                }
            }
        }
    }
    let entries = context
        .into_iter()
        .map(|(key, value)| (key, Value::Object(value)))
        .collect::<Vec<_>>();
    Ok(Value::Object(entries.into_iter().collect()))
}

fn parse_cases(cases: &Value, recheck: Option<&str>) -> Result<Vec<Case>> {
    let Some(items) = cases.as_array().filter(|items| !items.is_empty()) else {
        return Err(VerificationError::Value(
            "expected nonempty case list".to_owned(),
        ));
    };
    let mut seen = BTreeSet::new();
    let mut output = Vec::with_capacity(items.len());
    for row in items {
        let Some(object) = row.as_object() else {
            return Err(VerificationError::Value("expected a case list".to_owned()));
        };
        let observation = object
            .get("observation")
            .and_then(Value::as_str)
            .unwrap_or("");
        let key = object.get("id").and_then(Value::as_str);
        let actions = object.get("accepts").and_then(Value::as_array);
        let Some(key) = key else {
            return Err(VerificationError::Value(
                "expected unique nonempty case IDs".to_owned(),
            ));
        };
        if key.trim().is_empty() || !seen.insert(key.to_owned()) {
            return Err(VerificationError::Value(
                "expected unique nonempty case IDs".to_owned(),
            ));
        }
        if !is_sha256_str(observation) {
            return Err(VerificationError::Value(
                "expected lowercase observation SHA-256".to_owned(),
            ));
        }
        let Some(actions) = actions.filter(|items| !items.is_empty()) else {
            return Err(VerificationError::Value(
                "expected distinct nonempty accepted actions".to_owned(),
            ));
        };
        let mut accepted = BTreeSet::new();
        for action in actions {
            let Some(action) = action.as_str() else {
                return Err(VerificationError::Value(
                    "expected distinct nonempty accepted actions".to_owned(),
                ));
            };
            if action.trim().is_empty() || !accepted.insert(action.to_owned()) {
                return Err(VerificationError::Value(
                    "expected distinct nonempty accepted actions".to_owned(),
                ));
            }
        }
        if let Some(recheck) = recheck
            && !accepted.contains(recheck)
        {
            return Err(VerificationError::Value(
                "recheck must be an accepted action for every case".to_owned(),
            ));
        }
        output.push(Case {
            id: key.to_owned(),
            observation: observation.to_owned(),
            accepts: accepted,
        });
    }
    Ok(output)
}

fn compute_bound(
    cases: &[Case],
    context: Option<&BTreeMap<String, BTreeMap<String, String>>>,
    keys: &[String],
    recheck: Option<&str>,
    max_rechecks: Option<i64>,
) -> Result<Value> {
    let mut groups: BTreeMap<Vec<String>, (BTreeMap<String, u64>, u64)> = BTreeMap::new();
    for case in cases {
        let mut group = Vec::with_capacity(keys.len() + 1);
        group.push(case.observation.clone());
        if !keys.is_empty() {
            let Some(context) = context else {
                return Err(VerificationError::Value(
                    "expected aligned nonempty string context names and values".to_owned(),
                ));
            };
            let Some(fields) = context.get(&case.id) else {
                return Err(VerificationError::Value(
                    "expected aligned nonempty string context names and values".to_owned(),
                ));
            };
            for key in keys {
                let Some(value) = fields.get(key) else {
                    return Err(VerificationError::Value(
                        "expected aligned nonempty string context names and values".to_owned(),
                    ));
                };
                group.push(value.clone());
            }
        }
        let entry = groups.entry(group).or_insert_with(|| (BTreeMap::new(), 0));
        for action in &case.accepts {
            *entry.0.entry(action.clone()).or_insert(0) += 1;
        }
        entry.1 += 1;
    }
    let mut conflicts = 0_u64;
    let mut affected = 0_u64;
    let mut errors = 0_u64;
    for (votes, size) in groups.values() {
        let best = votes.values().copied().max().unwrap_or(0);
        let missed = size.saturating_sub(best);
        if missed > 0 {
            conflicts += 1;
            affected += *size;
            errors += missed;
        }
    }
    let rechecks = match recheck {
        None => None,
        Some(recheck) => {
            let mut total = 0_u64;
            for (votes, size) in groups.values() {
                let direct = votes
                    .iter()
                    .any(|(action, count)| action != recheck && count == size);
                if !direct {
                    total += *size;
                }
            }
            Some(total)
        }
    };
    let cases_count = u64::try_from(cases.len()).unwrap_or(u64::MAX);
    let mut result = Map::new();
    let mut decision = if errors > 0 { "hold" } else { "screen_only" };
    if let Some(max) = max_rechecks
        && rechecks.is_some_and(|needed| i64::try_from(needed).unwrap_or(i64::MAX) > max)
    {
        decision = "hold";
    }
    result.insert("decision".to_owned(), Value::String(decision.to_owned()));
    result.insert("cases".to_owned(), json!(cases_count));
    result.insert(
        "observations".to_owned(),
        json!(u64::try_from(groups.len()).unwrap_or(u64::MAX)),
    );
    result.insert("conflict_groups".to_owned(), json!(conflicts));
    result.insert("affected_cases".to_owned(), json!(affected));
    result.insert(
        "max_correct".to_owned(),
        json!(cases_count.saturating_sub(errors)),
    );
    result.insert("min_errors".to_owned(), json!(errors));
    if let Some(rechecks) = rechecks {
        result.insert("min_rechecks".to_owned(), json!(rechecks));
    }
    if let Some(max) = max_rechecks {
        result.insert("max_rechecks".to_owned(), json!(max));
    }
    Ok(Value::Object(result))
}

fn comparison(base: &Value, full: &Value, ties: Vec<Vec<String>>) -> Value {
    let mut result = full.as_object().cloned().unwrap_or_default();
    if let Some(value) = base.get("min_errors") {
        result.insert("base_min_errors".to_owned(), value.clone());
    }
    if let Some(value) = base.get("min_rechecks") {
        result.insert("base_min_rechecks".to_owned(), value.clone());
    }
    let minimum_sets: Vec<Value> = ties
        .into_iter()
        .map(|keys| Value::Array(keys.into_iter().map(Value::String).collect()))
        .collect();
    result.insert("minimum_sets".to_owned(), Value::Array(minimum_sets));
    Value::Object(result)
}

fn combinations(items: &[String], choose: usize) -> Vec<Vec<String>> {
    if choose == 0 {
        return vec![Vec::new()];
    }
    if choose > items.len() {
        return Vec::new();
    }
    let mut output = Vec::new();
    let mut indices: Vec<usize> = (0..choose).collect();
    loop {
        output.push(indices.iter().map(|index| items[*index].clone()).collect());
        let mut position = choose;
        loop {
            if position == 0 {
                return output;
            }
            position -= 1;
            if indices[position] != position + items.len() - choose {
                indices[position] += 1;
                for next in position + 1..choose {
                    indices[next] = indices[next - 1] + 1;
                }
                break;
            }
            if position == 0 {
                return output;
            }
        }
    }
}

type ContextMap = BTreeMap<String, BTreeMap<String, String>>;

fn parse_context(context: &Value, cases: &[Case]) -> Result<(ContextMap, Vec<String>)> {
    let Some(context_object) = context.as_object() else {
        return Err(VerificationError::Value(
            "expected context keyed by every case ID".to_owned(),
        ));
    };
    let case_ids: BTreeSet<&str> = cases.iter().map(|case| case.id.as_str()).collect();
    if context_object.len() != case_ids.len()
        || !context_object
            .keys()
            .all(|key| case_ids.contains(key.as_str()))
    {
        return Err(VerificationError::Value(
            "expected context keyed by every case ID".to_owned(),
        ));
    }
    let Some(first) = cases.first() else {
        return Err(VerificationError::Value(
            "expected nonempty case list".to_owned(),
        ));
    };
    let Some(first_fields) = context_object.get(&first.id).and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "expected 1–10 context fields and at most 512 cases".to_owned(),
        ));
    };
    if first_fields.is_empty() || first_fields.len() > 10 || cases.len() > 512 {
        return Err(VerificationError::Value(
            "expected 1–10 context fields and at most 512 cases".to_owned(),
        ));
    }
    let field_names: BTreeSet<&str> = first_fields.keys().map(String::as_str).collect();
    let mut parsed = BTreeMap::new();
    for (case_id, fields_value) in context_object {
        let Some(fields) = fields_value.as_object() else {
            return Err(VerificationError::Value(
                "expected aligned nonempty string context names and values".to_owned(),
            ));
        };
        if fields.len() != field_names.len()
            || !fields.keys().all(|key| field_names.contains(key.as_str()))
        {
            return Err(VerificationError::Value(
                "expected aligned nonempty string context names and values".to_owned(),
            ));
        }
        let mut row = BTreeMap::new();
        for (key, value) in fields {
            let Some(value) = value.as_str() else {
                return Err(VerificationError::Value(
                    "expected aligned nonempty string context names and values".to_owned(),
                ));
            };
            if key.trim().is_empty() || value.trim().is_empty() {
                return Err(VerificationError::Value(
                    "expected aligned nonempty string context names and values".to_owned(),
                ));
            }
            row.insert(key.clone(), value.to_owned());
        }
        parsed.insert(case_id.clone(), row);
    }
    let names: Vec<String> = field_names.into_iter().map(str::to_owned).collect();
    Ok((parsed, names))
}

/// Screen an optimistic decision ceiling over cases and optional context.
pub fn screen(
    cases: &Value,
    context: Option<&Value>,
    records: Option<&Value>,
    recheck: Option<&str>,
    max_rechecks: Option<i64>,
) -> Result<Value> {
    let context = context.filter(|value| !value.is_null());
    let records = records.filter(|value| !value.is_null());
    if let Some(limit) = max_rechecks
        && (recheck.is_none() || limit < 0)
    {
        return Err(VerificationError::Value(
            "max_rechecks requires a recheck action and a nonnegative integer budget".to_owned(),
        ));
    }
    let parsed_cases = parse_cases(cases, recheck)?;
    let metric = if recheck.is_none() {
        "min_errors"
    } else {
        "min_rechecks"
    };
    let mut context_owned: Option<Value> = None;
    if let Some(records) = records {
        if context.is_some() {
            return Err(VerificationError::Value(
                "supply context or records, not both".to_owned(),
            ));
        }
        let discovered = discover(records)?;
        let Some(observed) = discovered.as_object() else {
            return Err(VerificationError::Value(
                "expected records keyed by every case ID".to_owned(),
            ));
        };
        let case_ids: BTreeSet<&str> = parsed_cases.iter().map(|case| case.id.as_str()).collect();
        if observed.len() != case_ids.len()
            || !observed.keys().all(|key| case_ids.contains(key.as_str()))
        {
            return Err(VerificationError::Value(
                "expected records keyed by every case ID".to_owned(),
            ));
        }
        let any_varying = observed
            .values()
            .any(|value| value.as_object().is_some_and(|object| !object.is_empty()));
        if !any_varying {
            let base = compute_bound(&parsed_cases, None, &[], recheck, max_rechecks)?;
            return Ok(comparison(&base, &base, vec![Vec::new()]));
        }
        context_owned = Some(discovered);
    }
    let effective_context = context_owned.as_ref().or(context);
    let Some(context_value) = effective_context else {
        return compute_bound(&parsed_cases, None, &[], recheck, max_rechecks);
    };
    let (parsed_context, names) = parse_context(context_value, &parsed_cases)?;
    let base = compute_bound(
        &parsed_cases,
        Some(&parsed_context),
        &[],
        recheck,
        max_rechecks,
    )?;
    let full = compute_bound(
        &parsed_cases,
        Some(&parsed_context),
        &names,
        recheck,
        max_rechecks,
    )?;
    let target = full.get(metric).and_then(strict_i64);
    for size in 0..=names.len() {
        let mut ties = Vec::new();
        for keys in combinations(&names, size) {
            let bound = compute_bound(
                &parsed_cases,
                Some(&parsed_context),
                &keys,
                recheck,
                max_rechecks,
            )?;
            if bound.get(metric).and_then(strict_i64) == target {
                ties.push(keys);
            }
        }
        if !ties.is_empty() {
            return Ok(comparison(&base, &full, ties));
        }
    }
    Err(VerificationError::Integrity(
        "no minimum context set found".to_owned(),
    ))
}

/// Screen with no context, records, or recheck action.
pub fn screen_default(cases: &Value) -> Result<Value> {
    screen(cases, None, None, None, None)
}
