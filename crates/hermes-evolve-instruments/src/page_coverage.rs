//! Reconcile trusted read receipts against an independent, immutable page inventory.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{exact_u64, has_content, invalid, json_int, keys_equal, require_digest};

/// Identity of one inventory page: source identifier and one-based offset.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PageKey {
    /// Source identifier.
    source: String,
    /// One-based page offset.
    offset: u64,
}

impl PageKey {
    /// Render the key as the reference two-element JSON array.
    fn to_value(&self) -> Result<Value> {
        Ok(Value::Array(vec![
            Value::String(self.source.clone()),
            json_int(i128::from(self.offset))?,
        ]))
    }
}

/// Validate one lowercase SHA-256 value.
fn digest_value(value: &Value, message: &str) -> Result<String> {
    let digest = require_digest(value, message)?;
    Ok(digest.to_owned())
}

/// Parse one page row and return its key and raw digest value.
fn parse_page(row: &Value) -> Result<(PageKey, Value)> {
    let Some(items) = row.as_array() else {
        return invalid("expected [source ID, offset, digest or null]");
    };
    if items.len() != 3 {
        return invalid("expected [source ID, offset, digest or null]");
    }
    let source_message = "invalid source or offset";
    let Some(source) = items[0].as_str() else {
        return invalid(source_message);
    };
    let offset = exact_u64(&items[1], source_message)?;
    if !has_content(source) || offset < 1 {
        return invalid(source_message);
    }
    Ok((
        PageKey {
            source: source.to_owned(),
            offset,
        },
        items[2].clone(),
    ))
}

/// Reconcile read receipts against the required immutable page inventory.
pub fn check(snapshot: &Value, required: &Value, cells: &Value) -> Result<Value> {
    let snapshot_text = digest_value(snapshot, "expected lowercase SHA-256")?;
    let inventory_message = "expected a nonempty inventory and a cell list";
    let Some(required_items) = required.as_array() else {
        return invalid(inventory_message);
    };
    let Some(cell_items) = cells.as_array() else {
        return invalid(inventory_message);
    };
    if required_items.is_empty() {
        return invalid(inventory_message);
    }
    let mut expected: BTreeMap<PageKey, String> = BTreeMap::new();
    for row in required_items {
        let (key, parsed_digest) = parse_page(row)?;
        if expected.contains_key(&key) {
            return invalid("duplicate required page");
        }
        let digest = digest_value(&parsed_digest, "expected lowercase SHA-256")?;
        expected.insert(key, digest);
    }
    let mut seen: BTreeSet<PageKey> = BTreeSet::new();
    let mut conflicts: BTreeSet<PageKey> = BTreeSet::new();
    let mut duplicates = 0_i128;
    let mut failed = 0_i128;
    for cell_value in cell_items {
        let cell_message = "invalid cell, snapshot or dispatch count";
        let Some(cell) = cell_value.as_object() else {
            return invalid(cell_message);
        };
        if !keys_equal(cell, &["snapshot", "dispatched", "reads"]) {
            return invalid(cell_message);
        }
        if cell.get("snapshot").and_then(Value::as_str) != Some(snapshot_text.as_str()) {
            return invalid(cell_message);
        }
        let Some(reads) = cell.get("reads").and_then(Value::as_array) else {
            return invalid(cell_message);
        };
        let dispatched = exact_u64(cell.get("dispatched").unwrap_or(&Value::Null), cell_message)?;
        if u64::try_from(reads.len()).unwrap_or(u64::MAX) != dispatched {
            return invalid(cell_message);
        }
        for row in reads {
            let (key, parsed_digest) = parse_page(row)?;
            if !expected.contains_key(&key) {
                return invalid("read outside inventory");
            }
            if parsed_digest.is_null() {
                failed += 1;
                continue;
            }
            let digest = digest_value(&parsed_digest, "expected lowercase SHA-256")?;
            let wanted = expected.get(&key).map_or("", String::as_str);
            if digest != wanted {
                conflicts.insert(key);
            } else if !seen.insert(key.clone()) {
                duplicates += 1;
            }
        }
    }
    let missing: Vec<PageKey> = expected
        .keys()
        .filter(|key| !seen.contains(*key))
        .cloned()
        .collect();
    let mut missing_values = Vec::with_capacity(missing.len());
    for key in &missing {
        missing_values.push(key.to_value()?);
    }
    let mut conflict_values = Vec::with_capacity(conflicts.len());
    for key in &conflicts {
        conflict_values.push(key.to_value()?);
    }
    let hold = !missing.is_empty() || !conflicts.is_empty();
    let mut result = Map::new();
    result.insert(
        "decision".to_owned(),
        Value::String(if hold { "hold" } else { "coverage_only" }.to_owned()),
    );
    result.insert("missing".to_owned(), Value::Array(missing_values));
    result.insert("conflicts".to_owned(), Value::Array(conflict_values));
    result.insert("duplicates".to_owned(), json_int(duplicates)?);
    result.insert("failed".to_owned(), json_int(failed)?);
    Ok(Value::Object(result))
}

/// Reconcile a panel object using the reference keyword names.
pub fn check_panel(panel: &Value) -> Result<Value> {
    let Some(object) = panel.as_object() else {
        return invalid("expected panel object");
    };
    let missing = "missing panel field";
    let snapshot = object
        .get("snapshot")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let required = object
        .get("required")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let cells = object
        .get("cells")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    check(snapshot, required, cells)
}
