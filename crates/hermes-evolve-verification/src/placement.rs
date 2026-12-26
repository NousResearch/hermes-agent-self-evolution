//! Select a minimum diagnostic panel for a small, already observed patch family.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::{Result, VerificationError};
use crate::json::strict_i64;

/// Result of an exact diagnostic panel search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// Selected probe identifiers in pinned-then-search order.
    pub probes: Vec<String>,
    /// Full-panel equivalence classes of variant identifiers.
    pub classes: Vec<Vec<String>>,
}

/// One split mask, represented as the set of obligation bit positions.
type Mask = BTreeSet<usize>;

/// Return all required adjacent probes for a transition axis panel.
#[allow(clippy::cognitive_complexity)]
pub fn transition_pairs(axis: &Value, baseline: &Value) -> Result<Vec<String>> {
    let message = "unaligned transition panel";
    let Some(axis_object) = axis.as_object() else {
        return Err(VerificationError::Value(message.to_owned()));
    };
    let Some(baseline_object) = baseline.as_object() else {
        return Err(VerificationError::Value(message.to_owned()));
    };
    if axis_object.is_empty()
        || axis_object.len() != baseline_object.len()
        || !axis_object
            .keys()
            .all(|key| baseline_object.contains_key(key))
    {
        return Err(VerificationError::Value(message.to_owned()));
    }
    let coordinate_message = "expected probe ID, (domain, integer), and canonical observation";
    let mut lookup: BTreeMap<(String, i64), String> = BTreeMap::new();
    for (probe, point_value) in axis_object {
        if baseline_object.get(probe).and_then(Value::as_str).is_none() {
            return Err(VerificationError::Value(coordinate_message.to_owned()));
        }
        if probe.is_empty() {
            return Err(VerificationError::Value(coordinate_message.to_owned()));
        }
        let Some(point) = point_value.as_array() else {
            return Err(VerificationError::Value(coordinate_message.to_owned()));
        };
        if point.len() != 2 {
            return Err(VerificationError::Value(coordinate_message.to_owned()));
        }
        let Some(domain) = point
            .first()
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
        else {
            return Err(VerificationError::Value(coordinate_message.to_owned()));
        };
        let Some(integer) = point.get(1).and_then(strict_i64) else {
            return Err(VerificationError::Value(coordinate_message.to_owned()));
        };
        let key = (domain.to_owned(), integer);
        if lookup.insert(key, probe.clone()).is_some() {
            return Err(VerificationError::Value("duplicate coordinate".to_owned()));
        }
    }
    let mut required: BTreeSet<String> = BTreeSet::new();
    for ((domain, integer), left) in &lookup {
        let Some(next) = integer.checked_add(1) else {
            continue;
        };
        let Some(right) = lookup.get(&(domain.clone(), next)) else {
            continue;
        };
        let left_value = baseline_object.get(left).and_then(Value::as_str);
        let right_value = baseline_object.get(right).and_then(Value::as_str);
        if left_value != right_value {
            required.insert(left.clone());
            required.insert(right.clone());
        }
    }
    Ok(required.into_iter().collect())
}

/// Parse an optional panel boolean, rejecting any present non-boolean value.
fn panel_bool(object: &Map<String, Value>, key: &str) -> Result<bool> {
    match object.get(key) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(VerificationError::Value(
            "expected boolean panel options".to_owned(),
        )),
    }
}

/// Validate a JSON placement panel and return the selected diagnostic probes.
///
/// The panel holds `variants`, optional `required`, `coverage`, `stratify`,
/// and `preserve_failures` fields. The result contains only probe identifiers
/// and full-panel equivalence classes.
pub fn separate_panel(panel: &Value) -> Result<Value> {
    let Some(object) = panel.as_object() else {
        return Err(VerificationError::Value("expected panel object".to_owned()));
    };
    let Some(variants) = object.get("variants") else {
        return Err(VerificationError::Value("missing panel field".to_owned()));
    };
    let empty_required = Value::Array(Vec::new());
    let required = object.get("required").unwrap_or(&empty_required);
    let coverage = object.get("coverage").filter(|value| !value.is_null());
    let stratify = panel_bool(object, "stratify")?;
    let preserve_failures = panel_bool(object, "preserve_failures")?;
    let selection = separate(variants, required, coverage, stratify, preserve_failures)?;
    let mut result = Map::new();
    result.insert(
        "probes".to_owned(),
        Value::Array(selection.probes.into_iter().map(Value::String).collect()),
    );
    result.insert(
        "classes".to_owned(),
        Value::Array(
            selection
                .classes
                .into_iter()
                .map(|class| Value::Array(class.into_iter().map(Value::String).collect()))
                .collect(),
        ),
    );
    Ok(Value::Object(result))
}

/// Generate sorted index combinations of `choose` elements from `0..total`.
fn combinations(total: usize, choose: usize) -> Vec<Vec<usize>> {
    fn recurse(
        start: usize,
        remaining: usize,
        total: usize,
        current: &mut Vec<usize>,
        output: &mut Vec<Vec<usize>>,
    ) {
        if remaining == 0 {
            output.push(current.clone());
            return;
        }
        if start >= total {
            return;
        }
        for index in start..total {
            current.push(index);
            recurse(
                index.saturating_add(1),
                remaining.saturating_sub(1),
                total,
                current,
                output,
            );
            let _ = current.pop();
        }
    }
    let mut output = Vec::new();
    if choose == 0 || choose > total {
        return output;
    }
    let mut current = Vec::with_capacity(choose);
    recurse(0, choose, total, &mut current, &mut output);
    output
}

fn parse_coverage(
    coverage: &Value,
    probes: &[String],
) -> Result<BTreeMap<String, BTreeSet<String>>> {
    let Some(object) = coverage.as_object() else {
        return Err(VerificationError::Value("unaligned coverage".to_owned()));
    };
    if object.len() != probes.len() || !probes.iter().all(|probe| object.contains_key(probe)) {
        return Err(VerificationError::Value("unaligned coverage".to_owned()));
    }
    let mut parsed = BTreeMap::new();
    for probe in probes {
        let Some(features) = object.get(probe).and_then(Value::as_array) else {
            return Err(VerificationError::Value(
                "expected sets of nonempty context IDs".to_owned(),
            ));
        };
        let mut set = BTreeSet::new();
        for feature in features {
            let Some(name) = feature.as_str().filter(|name| !name.is_empty()) else {
                return Err(VerificationError::Value(
                    "expected sets of nonempty context IDs".to_owned(),
                ));
            };
            set.insert(name.to_owned());
        }
        parsed.insert(probe.clone(), set);
    }
    Ok(parsed)
}

fn parse_required(required: &Value) -> Result<Vec<String>> {
    let message = "unknown required probes";
    let Some(items) = required.as_array() else {
        return Err(VerificationError::Value(message.to_owned()));
    };
    let mut pinned = BTreeSet::new();
    for item in items {
        let Some(name) = item.as_str().filter(|name| !name.is_empty()) else {
            return Err(VerificationError::Value(message.to_owned()));
        };
        pinned.insert(name.to_owned());
    }
    Ok(pinned.into_iter().collect())
}

/// Select pinned and minimum split probes from a variant observation panel.
///
/// Each row maps the same probe IDs to canonical strings. Identical pair
/// splits collapse before the exact set cover, and an oversized search is
/// refused rather than approximated. With `preserve_failures`, every
/// observation must be `P` or `F`; the search then keeps a witness for each
/// direction in which a pass became a failure, plus a failure for every
/// non-clean revision.
#[allow(
    clippy::cognitive_complexity,
    clippy::manual_map,
    clippy::needless_range_loop,
    clippy::option_if_let_else,
    clippy::too_many_lines
)]
pub fn separate(
    rows: &Value,
    required: &Value,
    coverage: Option<&Value>,
    stratify: bool,
    preserve_failures: bool,
) -> Result<Selection> {
    let Some(row_map) = rows.as_object() else {
        return Err(VerificationError::Value(
            "expected 2–64 variants".to_owned(),
        ));
    };
    if !(2..=64).contains(&row_map.len()) {
        return Err(VerificationError::Value(
            "expected 2–64 variants".to_owned(),
        ));
    }
    if row_map.keys().any(std::string::String::is_empty) {
        return Err(VerificationError::Value("invalid variant ID".to_owned()));
    }
    let keys: Vec<String> = row_map.keys().cloned().collect();
    let Some(first) = keys
        .first()
        .and_then(|key| row_map.get(key))
        .and_then(Value::as_object)
    else {
        return Err(VerificationError::Value("expected 1–512 probes".to_owned()));
    };
    if first.is_empty() || first.len() > 512 {
        return Err(VerificationError::Value("expected 1–512 probes".to_owned()));
    }
    if first.keys().any(std::string::String::is_empty) {
        return Err(VerificationError::Value("invalid probe ID".to_owned()));
    }
    let probes: Vec<String> = first.keys().cloned().collect();
    let mut groups: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    for key in &keys {
        let Some(row) = row_map.get(key).and_then(Value::as_object) else {
            return Err(VerificationError::Value(
                "unaligned observations".to_owned(),
            ));
        };
        if row.len() != first.len() || !first.keys().all(|probe| row.contains_key(probe)) {
            return Err(VerificationError::Value(
                "unaligned observations".to_owned(),
            ));
        }
        let mut column = Vec::with_capacity(probes.len());
        for probe in &probes {
            let Some(Value::String(observation)) = row.get(probe) else {
                return Err(VerificationError::Value(
                    "expected canonical strings".to_owned(),
                ));
            };
            column.push(observation.clone());
        }
        if let Some((_, variants)) = groups.iter_mut().find(|(values, _)| *values == column) {
            variants.push(key.clone());
        } else {
            groups.push((column, vec![key.clone()]));
        }
    }
    let classes: Vec<Vec<String>> = groups
        .iter()
        .map(|(_, variants)| variants.clone())
        .collect();
    let probe_set: BTreeSet<&str> = probes.iter().map(String::as_str).collect();
    let pinned = parse_required(required)?;
    if pinned.iter().any(|name| !probe_set.contains(name.as_str())) {
        return Err(VerificationError::Value(
            "unknown required probes".to_owned(),
        ));
    }
    let indices: Vec<usize> = pinned
        .iter()
        .filter_map(|name| probes.iter().position(|probe| probe == name))
        .collect();
    if indices.len() != pinned.len() {
        return Err(VerificationError::Value(
            "unknown required probes".to_owned(),
        ));
    }

    let parsed_coverage = match coverage {
        Some(value) => Some(parse_coverage(value, &probes)?),
        None => None,
    };
    if stratify && parsed_coverage.is_none() {
        return Err(VerificationError::Value(
            "stratification requires coverage".to_owned(),
        ));
    }
    let mut features: BTreeMap<String, BTreeSet<(String, bool)>> = BTreeMap::new();
    if let Some(parsed) = &parsed_coverage {
        for probe in &probes {
            let Some(contexts) = parsed.get(probe) else {
                continue;
            };
            let mut varying = false;
            if stratify {
                let mut distinct = BTreeSet::new();
                for key in &keys {
                    if let Some(Value::String(value)) = row_map
                        .get(key)
                        .and_then(Value::as_object)
                        .and_then(|row| row.get(probe))
                    {
                        distinct.insert(value.as_str());
                    }
                }
                varying = distinct.len() > 1;
            }
            features.insert(
                probe.clone(),
                contexts
                    .iter()
                    .map(|name| (name.clone(), varying))
                    .collect(),
            );
        }
    }
    let mut columns: Vec<Vec<String>> = groups.iter().map(|(values, _)| values.clone()).collect();
    if preserve_failures {
        if columns
            .iter()
            .flatten()
            .any(|value| value.as_str() != "P" && value.as_str() != "F")
        {
            return Err(VerificationError::Value(
                "expected P or F for every probe".to_owned(),
            ));
        }
        let clean = vec!["P".to_owned(); probes.len()];
        if !columns.contains(&clean) {
            columns.push(clean);
        }
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    if preserve_failures {
        for left in 0..columns.len() {
            for right in 0..columns.len() {
                if left == right {
                    continue;
                }
                let lost_pinned = indices.iter().any(|index| {
                    columns[left][*index].as_str() == "P" && columns[right][*index].as_str() == "F"
                });
                if !lost_pinned {
                    pairs.push((left, right));
                }
            }
        }
    } else {
        for left in 0..columns.len() {
            for right in left.saturating_add(1)..columns.len() {
                let equal_pinned = indices
                    .iter()
                    .all(|index| columns[left][*index] == columns[right][*index]);
                if equal_pinned {
                    pairs.push((left, right));
                }
            }
        }
    }
    let mut uncovered: BTreeSet<(String, bool)> = BTreeSet::new();
    for contexts in features.values() {
        uncovered.extend(contexts.iter().cloned());
    }
    for probe in &pinned {
        if let Some(contexts) = features.get(probe) {
            for context in contexts {
                uncovered.remove(context);
            }
        }
    }
    if uncovered.len() > 512 {
        return Err(VerificationError::Value(
            "too many uncovered contexts".to_owned(),
        ));
    }
    let mut extra: BTreeMap<String, Mask> = probes
        .iter()
        .map(|probe| (probe.clone(), Mask::new()))
        .collect();
    if !uncovered.is_empty() {
        let mut positions: BTreeMap<(String, bool), usize> = BTreeMap::new();
        for (index, feature) in uncovered.iter().enumerate() {
            positions.insert(feature.clone(), pairs.len().saturating_add(index));
        }
        for probe in &probes {
            let Some(contexts) = features.get(probe) else {
                continue;
            };
            if let Some(mask) = extra.get_mut(probe) {
                for context in contexts {
                    if let Some(position) = positions.get(context) {
                        mask.insert(*position);
                    }
                }
            }
        }
    }
    if pairs.is_empty() && extra.values().all(Mask::is_empty) {
        return Ok(Selection {
            probes: pinned,
            classes,
        });
    }
    let mut splits: Vec<(Mask, String)> = Vec::new();
    for (probe_index, probe) in probes.iter().enumerate() {
        let mut mask = extra.get(probe).cloned().unwrap_or_default();
        for (bit, (left, right)) in pairs.iter().enumerate() {
            let left_value = &columns[*left][probe_index];
            let right_value = &columns[*right][probe_index];
            if left_value != right_value && (!preserve_failures || left_value.as_str() == "P") {
                mask.insert(bit);
            }
        }
        if mask.is_empty() || splits.iter().any(|(existing, _)| existing == &mask) {
            continue;
        }
        splits.push((mask, probe.clone()));
    }
    if splits.len() > 16 {
        return Err(VerificationError::Value(
            "more than 16 distinct splits".to_owned(),
        ));
    }
    if splits.is_empty() {
        return Ok(Selection {
            probes: pinned,
            classes,
        });
    }
    let mut full: Mask = Mask::new();
    for (mask, _) in &splits {
        full.extend(mask.iter().copied());
    }
    for count in 1..=splits.len() {
        for subset in combinations(splits.len(), count) {
            let mut covered: Mask = Mask::new();
            for index in &subset {
                if let Some((mask, _)) = splits.get(*index) {
                    covered.extend(mask.iter().copied());
                }
            }
            if covered == full {
                let mut selected = pinned.clone();
                for index in subset {
                    if let Some((_, probe)) = splits.get(index) {
                        selected.push(probe.clone());
                    }
                }
                return Ok(Selection {
                    probes: selected,
                    classes,
                });
            }
        }
    }
    Err(VerificationError::Value(
        "incomplete union of full-panel splits".to_owned(),
    ))
}
