//! Suggest preservation checks from baseline V4A deletion and replacement runs.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::Result;
use crate::value::{has_content, invalid};

/// Marker tokens injected into replacement hunks.
const MARKERS: [&str; 2] = ["SIBLING_8129", "Z_48e"];

/// Maximum text or token length accepted by the sibling scanner.
pub const MAX_SCAN_TEXT_BYTES: usize = 1024 * 1024;
/// Maximum scan work units spent validating sibling rows.
pub const MAX_SCAN_OPS: usize = 5_000_000;

/// Remaining work budget for bounded text scans.
struct ScanBudget {
    /// Work units left before failing closed.
    remaining: usize,
}

impl ScanBudget {
    /// Start a fresh scan budget.
    fn new() -> Self {
        Self {
            remaining: MAX_SCAN_OPS,
        }
    }

    /// Spend `ops` work units, failing closed when the budget is exhausted.
    fn spend(&mut self, ops: usize) -> Result<()> {
        let Some(remaining) = self.remaining.checked_sub(ops) else {
            return invalid("scan operation limit exceeded");
        };
        self.remaining = remaining;
        Ok(())
    }
}

/// Return true when `token` appears exactly once in `text`.
fn unique(text: &str, token: &str, budget: &mut ScanBudget) -> Result<bool> {
    if token.is_empty() {
        return Ok(false);
    }
    budget.spend(text.len().saturating_add(token.len()))?;
    let Some(first) = text.find(token) else {
        return Ok(false);
    };
    let Some(first_char) = text.get(first..).and_then(|rest| rest.chars().next()) else {
        return Ok(false);
    };
    let Some(next_start) = first.checked_add(first_char.len_utf8()) else {
        return Ok(false);
    };
    Ok(text
        .get(next_start..)
        .is_some_and(|rest| rest.find(token).is_none()))
}

/// Return true when removing one non-overlapping marker yields `value`.
fn marker_projection_matches(reply: &str, marker: &str, value: &str) -> bool {
    let Some(position) = reply.find(marker) else {
        return false;
    };
    let Some(after) = position.checked_add(marker.len()) else {
        return false;
    };
    if reply.get(after..).is_some_and(|rest| rest.contains(marker)) {
        return false;
    }
    let Some(prefix) = reply.get(..position) else {
        return false;
    };
    let Some(suffix) = reply.get(after..) else {
        return false;
    };
    prefix.len().saturating_add(suffix.len()) == value.len()
        && value.starts_with(prefix)
        && value.ends_with(suffix)
}

/// Validate baseline synthetic rows and return text/hunk pairs.
fn parse_rows(rows: &Value) -> Result<Vec<(String, String)>> {
    let message = "expected a unique one-line deletion and unused markers";
    let Some(items) = rows.as_array() else {
        return invalid(message);
    };
    let mut budget = ScanBudget::new();
    let mut parsed = Vec::new();
    for item in items {
        budget.spend(1)?;
        let Some(row) = item.as_array() else {
            return invalid(message);
        };
        if row.len() != 2 {
            return invalid(message);
        }
        let Some(text) = row[0].as_str() else {
            return invalid(message);
        };
        let Some(hunk) = row[1].as_str() else {
            return invalid(message);
        };
        if text.len() > MAX_SCAN_TEXT_BYTES || hunk.len() > MAX_SCAN_TEXT_BYTES {
            return invalid("scan input exceeds maximum size");
        }
        let token = hunk.strip_prefix('-').unwrap_or(hunk);
        if !hunk.starts_with('-')
            || !has_content(token)
            || token.contains('\n')
            || token.contains('\r')
            || !unique(text, token, &mut budget)?
        {
            return invalid(message);
        }
        budget.spend(text.len().saturating_mul(MARKERS.len()))?;
        if MARKERS.iter().any(|marker| text.contains(*marker)) {
            return invalid(message);
        }
        parsed.push((text.to_owned(), hunk.to_owned()));
    }
    Ok(parsed)
}

/// Build an ordered baseline batch from synthetic text and deletion hunks.
pub fn probes(rows: &Value) -> Result<Vec<(String, String)>> {
    let parsed = parse_rows(rows)?;
    let mut output = parsed.clone();
    for marker in MARKERS {
        for (text, hunk) in &parsed {
            output.push((text.clone(), format!("{hunk}\n+{marker}")));
        }
    }
    Ok(output)
}

/// Keep baseline deletions reproduced by both marker projections.
pub fn calibrate(rows: &Value, outputs: &Value) -> Result<BTreeMap<usize, String>> {
    let parsed = parse_rows(rows)?;
    let expected = parsed.len().saturating_mul(3);
    let Some(output_items) = outputs.as_array() else {
        return invalid("incomplete or extra baseline outputs");
    };
    if output_items.len() != expected {
        return invalid("incomplete or extra baseline outputs");
    }
    let n = parsed.len();
    let mut budget = ScanBudget::new();
    let mut keep = BTreeMap::new();
    for (index, baseline) in output_items.iter().take(n).enumerate() {
        let Some(value) = baseline.as_str() else {
            continue;
        };
        let mut valid = true;
        for (marker_index, marker) in MARKERS.iter().enumerate() {
            let position = n
                .saturating_mul(marker_index.saturating_add(1))
                .saturating_add(index);
            let Some(reply) = output_items.get(position).and_then(Value::as_str) else {
                valid = false;
                break;
            };
            if reply.len() > MAX_SCAN_TEXT_BYTES || value.len() > MAX_SCAN_TEXT_BYTES {
                return invalid("scan input exceeds maximum size");
            }
            budget.spend(reply.len().saturating_add(value.len()).saturating_mul(2))?;
            if !marker_projection_matches(reply, marker, value) {
                valid = false;
                break;
            }
        }
        if valid {
            keep.insert(index, value.to_owned());
        }
    }
    Ok(keep)
}
