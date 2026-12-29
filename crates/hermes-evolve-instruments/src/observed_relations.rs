//! Mine candidate equivalences from synthetic, aligned observations only.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::error::Result;
use crate::value::{as_object, invalid, same_keys};

/// Maximum number of distinct operation names accepted in one panel.
pub const MAX_OBSERVED_NAMES: usize = 512;
/// Maximum number of pairwise comparisons produced across observed groups.
pub const MAX_OBSERVED_PAIRS: usize = 50_000;

/// Reject panels with more operation names than the hard cap.
fn check_name_count(count: usize) -> Result<()> {
    if count > MAX_OBSERVED_NAMES {
        return invalid("too many observed operation names");
    }
    Ok(())
}

/// Reject group collections whose pair matrix exceeds the hard cap.
fn check_group_pair_budget(groups: &[Vec<String>]) -> Result<()> {
    let mut names = 0_usize;
    let mut pairs = 0_usize;
    for group in groups {
        names = names.saturating_add(group.len());
        let group_len = group.len();
        pairs = pairs.saturating_add(group_len.saturating_mul(group_len.saturating_sub(1)) / 2);
    }
    check_name_count(names)?;
    if pairs > MAX_OBSERVED_PAIRS {
        return invalid("observed pair matrix exceeds maximum size");
    }
    Ok(())
}

/// Validate one observation value: a string or unavailable `null`.
fn observation(value: Option<&Value>) -> Result<Option<&str>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(_) => invalid("serialize observations as strings; use None for unavailable"),
    }
}

/// Return the first row operation names of a panel.
fn first_names(rows: &Value) -> Result<Vec<String>> {
    let panel = as_object(rows, "supply at least four calibration contexts")?;
    if panel.len() < 4 {
        return invalid("supply at least four calibration contexts");
    }
    let Some(first) = panel.values().next() else {
        return invalid("supply at least four calibration contexts");
    };
    let row = as_object(first, "expected named operations")?;
    if row.is_empty() || row.keys().any(std::string::String::is_empty) {
        return invalid("expected named operations");
    }
    check_name_count(row.len())?;
    Ok(row.keys().cloned().collect())
}

/// Group operations with identical, complete, nonconstant calibration outputs.
pub fn discover(rows: &Value) -> Result<Vec<Vec<String>>> {
    let panel = as_object(rows, "supply at least four calibration contexts")?;
    let names = first_names(rows)?;
    let first = panel.values().next().and_then(Value::as_object);
    for value in panel.values() {
        let row = as_object(value, "misaligned calibration operations")?;
        if first.is_some_and(|base| !same_keys(row, base)) {
            return invalid("misaligned calibration operations");
        }
    }
    let mut groups: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    let mut group_positions: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    for name in &names {
        let mut column: Vec<String> = Vec::with_capacity(panel.len());
        let mut complete = true;
        for value in panel.values() {
            let row = as_object(value, "misaligned calibration operations")?;
            match observation(row.get(name))? {
                Some(text) => column.push(text.to_owned()),
                None => complete = false,
            }
        }
        if !complete {
            continue;
        }
        let distinct: BTreeSet<&String> = column.iter().collect();
        if distinct.len() <= 1 {
            continue;
        }
        if let Some(&position) = group_positions.get(&column) {
            if let Some((_, names_in_group)) = groups.get_mut(position) {
                names_in_group.push(name.clone());
            }
        } else {
            let position = groups.len();
            group_positions.insert(column.clone(), position);
            groups.push((column, vec![name.clone()]));
        }
    }
    Ok(groups
        .into_iter()
        .filter(|(_, names_in_group)| names_in_group.len() > 1)
        .map(|(_, names_in_group)| names_in_group)
        .collect())
}

/// Return the first row operation names of a validated peer panel.
fn operation_names(peer: &Value) -> Result<BTreeSet<String>> {
    let panel = as_object(peer, "peers must share context and operation IDs")?;
    let Some(first) = panel.values().next() else {
        return invalid("peers must share context and operation IDs");
    };
    let row = as_object(first, "peers must share context and operation IDs")?;
    check_name_count(row.len())?;
    Ok(row.keys().cloned().collect())
}

/// Intersect peer equivalences without reading the named target's observations.
pub fn transfer(panels: &Value, target: &str) -> Result<Vec<Vec<String>>> {
    let message = "name the target and supply at least two peer panels";
    let Some(panel_map) = panels.as_object() else {
        return invalid(message);
    };
    if !panel_map.contains_key(target) || panel_map.len() < 3 {
        return invalid(message);
    }
    let peers: Vec<&Value> = panel_map
        .iter()
        .filter(|(key, _)| key.as_str() != target)
        .map(|(_, value)| value)
        .collect();
    let Some(first_peer) = peers.first() else {
        return invalid(message);
    };
    let mut groups = discover(first_peer)?;
    let names = operation_names(first_peer)?;
    for peer in peers.iter().skip(1) {
        let other = discover(peer)?;
        let peer_object = as_object(peer, "peers must share context and operation IDs")?;
        let first_object = as_object(first_peer, "peers must share context and operation IDs")?;
        if !same_keys(peer_object, first_object) || operation_names(peer)? != names {
            return invalid("peers must share context and operation IDs");
        }
        let mut membership: BTreeMap<String, usize> = BTreeMap::new();
        for (index, group) in other.iter().enumerate() {
            for name in group {
                membership.insert(name.clone(), index);
            }
        }
        let mut pieces: Vec<((usize, usize), Vec<String>)> = Vec::new();
        for (group_index, group) in groups.iter().enumerate() {
            for name in group {
                let Some(&other_index) = membership.get(name) else {
                    continue;
                };
                let key = (group_index, other_index);
                if let Some((_, names_in_piece)) =
                    pieces.iter_mut().find(|(existing, _)| *existing == key)
                {
                    names_in_piece.push(name.clone());
                } else {
                    pieces.push((key, vec![name.clone()]));
                }
            }
        }
        groups = pieces
            .into_iter()
            .filter(|(_, names_in_piece)| names_in_piece.len() > 1)
            .map(|(_, names_in_piece)| names_in_piece)
            .collect();
    }
    groups.sort();
    Ok(groups)
}

/// Report observed contrasts without assigning blame or returning a grade.
pub fn inspect_row(groups: &[Vec<String>], row: &Value) -> Result<BTreeMap<Vec<String>, String>> {
    let object = as_object(row, "expected observation mapping")?;
    let total_names = groups
        .iter()
        .fold(0_usize, |total, group| total.saturating_add(group.len()));
    check_name_count(total_names)?;
    let mut result = BTreeMap::new();
    for group in groups {
        let mut values: BTreeSet<&str> = BTreeSet::new();
        let mut unknown = false;
        for name in group {
            match observation(object.get(name))? {
                Some(text) => {
                    values.insert(text);
                }
                None => unknown = true,
            }
        }
        let status = if unknown {
            "unknown"
        } else if values.len() <= 1 {
            "equal"
        } else {
            "different"
        };
        result.insert(group.clone(), status.to_owned());
    }
    Ok(result)
}

/// Compare frozen pairs across revisions.
pub fn changes(
    groups: &[Vec<String>],
    before: &Value,
    after: &Value,
) -> Result<BTreeMap<(String, String), String>> {
    let before_map = as_object(before, "expected observation mapping")?;
    let after_map = as_object(after, "expected observation mapping")?;
    check_group_pair_budget(groups)?;
    let mut result = BTreeMap::new();
    for group in groups {
        for first in 0..group.len() {
            for second in first.saturating_add(1)..group.len() {
                let Some(left) = group.get(first) else {
                    continue;
                };
                let Some(right) = group.get(second) else {
                    continue;
                };
                let x = observation(before_map.get(left))?;
                let y = observation(before_map.get(right))?;
                let u = observation(after_map.get(left))?;
                let v = observation(after_map.get(right))?;
                let status = match (x, y, u, v) {
                    (Some(x), Some(y), Some(u), Some(v)) => match (x == y, u == v) {
                        (true, true) => "stable",
                        (true, false) => "split",
                        (false, true) => "joined",
                        (false, false) => "persistent",
                    },
                    _ => "unknown",
                };
                result.insert((left.clone(), right.clone()), status.to_owned());
            }
        }
    }
    Ok(result)
}

/// Convert grouped operation names to JSON arrays for callers that need it.
pub fn groups_to_value(groups: &[Vec<String>]) -> Value {
    Value::Array(
        groups
            .iter()
            .map(|group| Value::Array(group.iter().cloned().map(Value::String).collect()))
            .collect(),
    )
}
