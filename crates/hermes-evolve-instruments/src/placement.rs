//! Select a minimum diagnostic panel for a small, already observed patch family.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::bits::BitSet;
use crate::error::{InstrumentsError, Result};
use crate::value::{as_object, exact_i64, invalid, keys_equal, same_keys};

/// Per-probe coverage obligations keyed by probe identifier.
type CoverageMap = BTreeMap<String, BTreeSet<(String, bool)>>;

/// Result of an exact diagnostic panel search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// Selected probe identifiers in pinned-then-sorted order.
    pub probes: Vec<String>,
    /// Full-panel equivalence classes of variant identifiers.
    pub classes: Vec<Vec<String>>,
}

/// Validated variant observation panel.
struct VariantPanel<'a> {
    /// Variant identifier to probe observation mapping.
    rows: &'a Map<String, Value>,
    /// Sorted variant identifiers.
    sorted_keys: Vec<String>,
    /// Sorted probe identifiers.
    probes: Vec<String>,
    /// Distinct observation columns with their variant identifiers.
    groups: Vec<(Vec<String>, Vec<String>)>,
    /// Probe identifiers present in every row.
    probe_set: BTreeSet<String>,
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

/// Return all required adjacent probes for a transition axis panel.
pub fn transition_pairs(axis: &Value, baseline: &Value) -> Result<Vec<String>> {
    let message = "unaligned transition panel";
    let Some(axis_object) = axis.as_object() else {
        return invalid(message);
    };
    let Some(baseline_object) = baseline.as_object() else {
        return invalid(message);
    };
    if axis_object.is_empty() || !same_keys(axis_object, baseline_object) {
        return invalid(message);
    }
    let coordinate_message = "expected probe ID, (domain, integer), and canonical observation";
    let mut lookup: BTreeMap<(String, i64), String> = BTreeMap::new();
    for (probe, point_value) in axis_object {
        let Some(baseline_value) = baseline_object.get(probe) else {
            return invalid(coordinate_message);
        };
        if !matches!(baseline_value, Value::String(_)) || probe.is_empty() {
            return invalid(coordinate_message);
        }
        let Some(point) = point_value.as_array() else {
            return invalid(coordinate_message);
        };
        if point.len() != 2 {
            return invalid(coordinate_message);
        }
        let Some(domain) = point.first().and_then(Value::as_str) else {
            return invalid(coordinate_message);
        };
        if domain.is_empty() {
            return invalid(coordinate_message);
        }
        let Some(second) = point.get(1) else {
            return invalid(coordinate_message);
        };
        let Ok(integer) = exact_i64(second, coordinate_message) else {
            return invalid(coordinate_message);
        };
        let key = (domain.to_owned(), integer);
        if lookup.contains_key(&key) {
            return invalid("duplicate coordinate");
        }
        lookup.insert(key, probe.clone());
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

/// Validate the variant observation panel and collapse identical columns.
fn parse_variants(variants: &Value) -> Result<VariantPanel<'_>> {
    let variant_message = "expected 2–64 variants";
    let Some(rows) = variants.as_object() else {
        return invalid(variant_message);
    };
    if !(2..=64).contains(&rows.len()) {
        return invalid(variant_message);
    }
    if rows.keys().any(std::string::String::is_empty) {
        return invalid("invalid variant ID");
    }
    let sorted_keys: Vec<String> = rows.keys().cloned().collect();
    let Some(first_key) = sorted_keys.first() else {
        return invalid(variant_message);
    };
    let Some(first) = rows.get(first_key).and_then(Value::as_object) else {
        return invalid("expected 1–512 probes");
    };
    if first.is_empty() || first.len() > 512 {
        return invalid("expected 1–512 probes");
    }
    if first.keys().any(std::string::String::is_empty) {
        return invalid("invalid probe ID");
    }
    let probes: Vec<String> = first.keys().cloned().collect();
    let probe_refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let mut groups: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    for key in &sorted_keys {
        let Some(row_value) = rows.get(key) else {
            return invalid("unaligned observations");
        };
        let Some(row) = row_value.as_object() else {
            return invalid("unaligned observations");
        };
        if !keys_equal(row, &probe_refs) {
            return invalid("unaligned observations");
        }
        if row.values().any(|value| !matches!(value, Value::String(_))) {
            return invalid("expected canonical strings");
        }
        let mut column = Vec::with_capacity(probes.len());
        for probe in &probes {
            let Some(Value::String(observation)) = row.get(probe) else {
                return invalid("expected canonical strings");
            };
            column.push(observation.clone());
        }
        if let Some((_, variants_in_group)) =
            groups.iter_mut().find(|(values, _)| *values == column)
        {
            variants_in_group.push(key.clone());
        } else {
            groups.push((column, vec![key.clone()]));
        }
    }
    let probe_set = probes.iter().cloned().collect();
    Ok(VariantPanel {
        rows,
        sorted_keys,
        probes,
        groups,
        probe_set,
    })
}

/// Validate the pinned probe list against the panel inventory.
fn parse_required(required: &Value, panel: &VariantPanel<'_>) -> Result<Vec<String>> {
    let message = "unknown required probes";
    let Some(items) = required.as_array() else {
        return invalid(message);
    };
    let mut pinned = BTreeSet::new();
    for item in items {
        let Some(name) = item.as_str() else {
            return invalid(message);
        };
        if !panel.probe_set.contains(name) {
            return invalid(message);
        }
        pinned.insert(name.to_owned());
    }
    Ok(pinned.into_iter().collect())
}

/// Parse optional coverage obligations, applying stratification when requested.
fn parse_coverage(
    panel: &VariantPanel<'_>,
    coverage: Option<&Value>,
    stratify: bool,
) -> Result<Option<CoverageMap>> {
    if stratify && coverage.is_none() {
        return invalid("stratification requires coverage");
    }
    let Some(coverage_value) = coverage else {
        return Ok(None);
    };
    let Some(coverage_object) = coverage_value.as_object() else {
        return invalid("unaligned coverage");
    };
    let probe_refs: Vec<&str> = panel.probes.iter().map(String::as_str).collect();
    if !keys_equal(coverage_object, &probe_refs) {
        return invalid("unaligned coverage");
    }
    let mut varying: BTreeMap<String, bool> = BTreeMap::new();
    if stratify {
        for probe in &panel.probes {
            let mut distinct: BTreeSet<&str> = BTreeSet::new();
            for key in &panel.sorted_keys {
                if let Some(Value::String(value)) = panel
                    .rows
                    .get(key)
                    .and_then(Value::as_object)
                    .and_then(|row| row.get(probe))
                {
                    distinct.insert(value.as_str());
                }
            }
            varying.insert(probe.clone(), distinct.len() > 1);
        }
    }
    let mut parsed_coverage: CoverageMap = BTreeMap::new();
    for probe in &panel.probes {
        let Some(features_value) = coverage_object.get(probe) else {
            return invalid("unaligned coverage");
        };
        let Some(features) = features_value.as_array() else {
            return invalid("expected sets of nonempty context IDs");
        };
        let mut parsed = BTreeSet::new();
        let flag = *varying.get(probe).unwrap_or(&false);
        for feature in features {
            let Some(name) = feature.as_str() else {
                return invalid("expected sets of nonempty context IDs");
            };
            if name.is_empty() {
                return invalid("expected sets of nonempty context IDs");
            }
            parsed.insert((name.to_owned(), flag));
        }
        parsed_coverage.insert(probe.clone(), parsed);
    }
    Ok(Some(parsed_coverage))
}

/// Build unordered pairs of distinct columns that agree on all pinned probes.
fn pinned_pairs(panel: &VariantPanel<'_>, pinned: &[String]) -> Vec<(usize, usize)> {
    let pinned_indices: Vec<usize> = pinned
        .iter()
        .filter_map(|name| panel.probes.iter().position(|probe| probe == name))
        .collect();
    let mut pairs = Vec::new();
    for left in 0..panel.groups.len() {
        for right in left.saturating_add(1)..panel.groups.len() {
            let equal_pinned = pinned_indices.iter().all(|index| {
                panel
                    .groups
                    .get(left)
                    .and_then(|(values, _)| values.get(*index))
                    == panel
                        .groups
                        .get(right)
                        .and_then(|(values, _)| values.get(*index))
            });
            if equal_pinned {
                pairs.push((left, right));
            }
        }
    }
    pairs
}

/// Build per-probe obligation bitsets for uncovered coverage contexts.
fn extra_masks(
    panel: &VariantPanel<'_>,
    pinned: &[String],
    pair_count: usize,
    coverage: Option<&CoverageMap>,
) -> Result<(BTreeMap<String, BitSet>, usize)> {
    let mut uncovered: BTreeSet<(String, bool)> = BTreeSet::new();
    if let Some(parsed) = coverage {
        for features in parsed.values() {
            uncovered.extend(features.iter().cloned());
        }
        for probe in pinned {
            if let Some(features) = parsed.get(probe) {
                for feature in features {
                    uncovered.remove(feature);
                }
            }
        }
        if uncovered.len() > 512 {
            return invalid("too many uncovered contexts");
        }
    }
    let total_bits = pair_count.saturating_add(uncovered.len());
    let mut extra: BTreeMap<String, BitSet> = panel
        .probes
        .iter()
        .map(|probe| (probe.clone(), BitSet::new(total_bits)))
        .collect();
    if let Some(parsed) = coverage {
        let bit_positions: BTreeMap<(String, bool), usize> = uncovered
            .iter()
            .enumerate()
            .map(|(index, feature)| (feature.clone(), pair_count.saturating_add(index)))
            .collect();
        for probe in &panel.probes {
            let Some(features) = parsed.get(probe) else {
                continue;
            };
            let Some(mask) = extra.get_mut(probe) else {
                continue;
            };
            for feature in features {
                if let Some(position) = bit_positions.get(feature) {
                    mask.set(*position);
                }
            }
        }
    }
    Ok((extra, total_bits))
}

/// Build distinct split masks in probe order, keeping only the first probe.
fn split_masks(
    panel: &VariantPanel<'_>,
    pairs: &[(usize, usize)],
    extra: &BTreeMap<String, BitSet>,
) -> Result<Vec<(BitSet, String)>> {
    let mut splits: Vec<(BitSet, String)> = Vec::new();
    for (probe_index, probe) in panel.probes.iter().enumerate() {
        let mut mask = extra.get(probe).cloned().unwrap_or_default();
        for (pair_index, (left, right)) in pairs.iter().enumerate() {
            let left_value = panel
                .groups
                .get(*left)
                .and_then(|(values, _)| values.get(probe_index));
            let right_value = panel
                .groups
                .get(*right)
                .and_then(|(values, _)| values.get(probe_index));
            if left_value != right_value {
                mask.set(pair_index);
            }
        }
        if !mask.is_empty() && !splits.iter().any(|(existing, _)| *existing == mask) {
            splits.push((mask, probe.clone()));
        }
    }
    if splits.len() > 16 {
        return invalid("more than 16 distinct splits");
    }
    Ok(splits)
}

/// Search split subsets in cardinality and lexicographic order.
fn search_splits(
    splits: &[(BitSet, String)],
    total_bits: usize,
    pinned: &[String],
    classes: &[Vec<String>],
) -> Result<Selection> {
    let full = BitSet::full(total_bits);
    for count in 1..=splits.len() {
        for subset in combinations(splits.len(), count) {
            let mut covered = BitSet::new(total_bits);
            for index in &subset {
                if let Some((mask, _)) = splits.get(*index) {
                    covered.union_assign(mask);
                }
            }
            if covered == full {
                let mut selected = pinned.to_vec();
                for index in subset {
                    if let Some((_, probe)) = splits.get(index) {
                        selected.push(probe.clone());
                    }
                }
                return Ok(Selection {
                    probes: selected,
                    classes: classes.to_vec(),
                });
            }
        }
    }
    invalid("incomplete union of full-panel splits")
}

/// Select pinned and minimum split probes from a variant observation panel.
///
/// Pass `coverage` as `None` for no coverage obligations, or `Some(value)` for
/// an explicit coverage mapping.
pub fn separate(
    variants: &Value,
    required: &Value,
    coverage: Option<&Value>,
    stratify: bool,
) -> Result<Selection> {
    let panel = parse_variants(variants)?;
    let pinned = parse_required(required, &panel)?;
    let pairs = pinned_pairs(&panel, &pinned);
    let parsed_coverage = parse_coverage(&panel, coverage, stratify)?;
    let (extra, total_bits) = extra_masks(&panel, &pinned, pairs.len(), parsed_coverage.as_ref())?;
    let classes: Vec<Vec<String>> = panel
        .groups
        .iter()
        .map(|(_, variants_in_group)| variants_in_group.clone())
        .collect();
    if pairs.is_empty() && extra.values().all(BitSet::is_empty) {
        return Ok(Selection {
            probes: pinned,
            classes,
        });
    }
    let splits = split_masks(&panel, &pairs, &extra)?;
    search_splits(&splits, total_bits, &pinned, &classes)
}

/// Select probes from a JSON panel wrapper.
pub fn separate_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let variants = object
        .get("variants")
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let empty_required = Value::Array(Vec::new());
    let required = object.get("required").unwrap_or(&empty_required);
    let coverage = match object.get("coverage") {
        None | Some(Value::Null) => None,
        Some(value) => Some(value),
    };
    let stratify = object
        .get("stratify")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let selection = separate(variants, required, coverage, stratify)?;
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
