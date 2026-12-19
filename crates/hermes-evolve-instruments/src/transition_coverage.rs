//! Compare directed witnesses on one ordered history, not counts of test variants.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{as_object, invalid, is_clean, json_int};

/// Return true for a nonempty identifier without surrounding whitespace.
fn named(key: &str) -> bool {
    !key.is_empty() && is_clean(key)
}

/// Validate revision identifiers and ordered outcome suites.
fn validate(
    revisions: &Value,
    reference: &Value,
    candidate: &Value,
    width: usize,
) -> Result<Vec<String>> {
    let Some(items) = revisions.as_array() else {
        return invalid("expected at least two distinct identifiers");
    };
    if items.len() < 2 {
        return invalid("expected at least two distinct identifiers");
    }
    let mut revision_names = Vec::with_capacity(items.len());
    let mut seen = BTreeSet::new();
    for item in items {
        let Some(name) = item.as_str() else {
            return invalid("expected at least two distinct identifiers");
        };
        if !named(name) || !seen.insert(name.to_owned()) {
            return invalid("expected at least two distinct identifiers");
        }
        revision_names.push(name.to_owned());
    }
    for suite_value in [reference, candidate] {
        let Some(suite) = suite_value.as_object() else {
            return invalid("expected a nonempty mapping of test identifiers to outcomes");
        };
        if suite.is_empty() || !suite.keys().all(|key| named(key)) {
            return invalid("expected a nonempty mapping of test identifiers to outcomes");
        }
        for outcomes in suite.values() {
            let Some(row) = outcomes.as_str() else {
                return invalid("expected one P or F per observation for every test");
            };
            let characters: Vec<char> = row.chars().collect();
            if characters.len() != width
                || characters
                    .iter()
                    .any(|character| !matches!(character, 'P' | 'F'))
            {
                return invalid("expected one P or F per observation for every test");
            }
        }
    }
    Ok(revision_names)
}

/// Count directed flips and collect their edge indices.
fn changes(suite: &Value, direction: (char, char)) -> Result<(BTreeSet<usize>, i128)> {
    let Some(object) = suite.as_object() else {
        return invalid("expected a nonempty mapping of test identifiers to outcomes");
    };
    let mut hits = BTreeSet::new();
    let mut flips = 0_i128;
    for outcomes in object.values() {
        let Some(row) = outcomes.as_str() else {
            continue;
        };
        let characters: Vec<char> = row.chars().collect();
        for (index, pair) in characters.windows(2).enumerate() {
            if pair.first() == Some(&direction.0) && pair.get(1) == Some(&direction.1) {
                hits.insert(index);
                flips += 1;
            }
        }
    }
    Ok((hits, flips))
}

/// Render sorted edge indices as contemporary revision pairs.
fn edges(revisions: &[String], indices: &BTreeSet<usize>) -> Vec<Value> {
    indices
        .iter()
        .filter_map(|index| {
            let left = revisions.get(*index)?;
            let right = revisions.get(index.saturating_add(1))?;
            Some(Value::Array(vec![
                Value::String(left.clone()),
                Value::String(right.clone()),
            ]))
        })
        .collect()
}

/// Build the report row for one directed transition class.
fn transition_report(
    label: &str,
    direction: (char, char),
    revisions: &[String],
    reference: &Value,
    candidate: &Value,
) -> Result<(String, Value, bool, bool, i128)> {
    let (base, base_count) = changes(reference, direction)?;
    let (trial, trial_count) = changes(candidate, direction)?;
    let shared_indices: BTreeSet<usize> = base.intersection(&trial).copied().collect();
    let missed_indices: BTreeSet<usize> = base.difference(&trial).copied().collect();
    let added_indices: BTreeSet<usize> = trial.difference(&base).copied().collect();
    let missed_empty = missed_indices.is_empty();
    let added_empty = added_indices.is_empty();
    let mut row = Map::new();
    row.insert("reference_flips".to_owned(), json_int(base_count)?);
    row.insert("candidate_flips".to_owned(), json_int(trial_count)?);
    row.insert(
        "shared".to_owned(),
        Value::Array(edges(revisions, &shared_indices)),
    );
    row.insert(
        "missed".to_owned(),
        Value::Array(edges(revisions, &missed_indices)),
    );
    row.insert(
        "added".to_owned(),
        Value::Array(edges(revisions, &added_indices)),
    );
    Ok((
        label.to_owned(),
        Value::Object(row),
        missed_empty,
        added_empty,
        base_count,
    ))
}

/// Compare historical test outcome changes between two suites.
pub fn screen(revisions: &Value, reference: &Value, candidate: &Value) -> Result<Value> {
    let width = revisions.as_array().map_or(0, Vec::len);
    let revision_names = validate(revisions, reference, candidate, width)?;
    let fixes = transition_report("fixes", ('F', 'P'), &revision_names, reference, candidate)?;
    let regressions = transition_report(
        "regressions",
        ('P', 'F'),
        &revision_names,
        reference,
        candidate,
    )?;
    let regressions_preserved = regressions.2;
    let preserved = fixes.2 && regressions_preserved;
    let adds = !fixes.3 || !regressions.3;
    let calibrated = fixes.4 != 0 || regressions.4 != 0;
    let hold = !(calibrated && preserved && adds);
    let mut result = Map::new();
    result.insert("fixes".to_owned(), fixes.1);
    result.insert("regressions".to_owned(), regressions.1);
    result.insert(
        "no_observed_loss".to_owned(),
        Value::Bool(regressions_preserved),
    );
    result.insert("reference_signal".to_owned(), Value::Bool(calibrated));
    result.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(result))
}

/// Extract observed behavioural signatures from one mechanism suite.
fn signatures(suite: &Value) -> Result<BTreeSet<String>> {
    let Some(object) = suite.as_object() else {
        return invalid("expected a nonempty mapping of test identifiers to outcomes");
    };
    let mut observed = BTreeSet::new();
    for outcomes in object.values() {
        let Some(row) = outcomes.as_str() else {
            continue;
        };
        let characters: Vec<char> = row.chars().collect();
        let parent = characters.first().copied();
        let neither = characters.get(1).copied();
        let both = characters.get(4).copied();
        let child = characters.get(5).copied();
        if parent != neither || both != child {
            return invalid("neither/both must reproduce parent/child for each test");
        }
        let middle: String = characters.iter().skip(1).take(4).copied().collect();
        let distinct: BTreeSet<char> = middle.chars().collect();
        if distinct.len() > 1 {
            observed.insert(middle);
        }
    }
    Ok(observed)
}

/// Compare two-component mechanism responses on a six-column panel.
pub fn mechanisms(components: &Value, reference: &Value, candidate: &Value) -> Result<Value> {
    let revision_names = validate(components, reference, candidate, 6)?;
    if revision_names.len() != 2 {
        return invalid("expected exactly two components");
    }
    let base = signatures(reference)?;
    let trial = signatures(candidate)?;
    let shared: Vec<Value> = base
        .intersection(&trial)
        .cloned()
        .map(Value::String)
        .collect();
    let missed: Vec<Value> = base
        .difference(&trial)
        .cloned()
        .map(Value::String)
        .collect();
    let added: Vec<Value> = trial
        .difference(&base)
        .cloned()
        .map(Value::String)
        .collect();
    let hold = !(!base.is_empty() && base.is_subset(&trial) && base.len() < trial.len());
    let mut result = Map::new();
    result.insert(
        "components".to_owned(),
        Value::Array(revision_names.into_iter().map(Value::String).collect()),
    );
    result.insert("shared".to_owned(), Value::Array(shared));
    result.insert("missed".to_owned(), Value::Array(missed));
    result.insert("added".to_owned(), Value::Array(added));
    result.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(result))
}

/// Compare a transition panel object using the reference keyword names.
pub fn screen_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let revisions = object
        .get("revisions")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let reference = object
        .get("reference")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let candidate = object
        .get("candidate")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    screen(revisions, reference, candidate)
}

/// Compare a mechanism panel object using the reference keyword names.
pub fn mechanisms_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let components = object
        .get("components")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let reference = object
        .get("reference")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let candidate = object
        .get("candidate")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    mechanisms(components, reference, candidate)
}
