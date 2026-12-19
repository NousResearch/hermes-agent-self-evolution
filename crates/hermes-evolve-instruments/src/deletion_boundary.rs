//! Host-side byte-preservation cases for single exact V4A row deletions.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::Result;
use crate::pyjson::split_lines_python;
use crate::value::{has_content, invalid};

/// Maximum text or token length accepted by the deletion scanner.
pub const MAX_SCAN_TEXT_BYTES: usize = 1024 * 1024;
/// Maximum scan work units spent validating and expanding one deletion case.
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

/// Return true when `token` occurs exactly once in `text`.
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

/// Return true when `text` contains a carriage return not followed by a newline.
fn has_lone_cr(text: &str) -> bool {
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        if character == '\r' {
            if characters.peek() == Some(&'\n') {
                let _ = characters.next();
            } else {
                return true;
            }
        }
    }
    false
}

/// Return true when trimming spaces and tabs leaves no content.
fn blank_space_tab(text: &str) -> bool {
    text.chars()
        .all(|character| character == ' ' || character == '\t')
}

/// Expand one exact single-line deletion into labeled input/expectation cases.
pub fn expand(text: &str, hunk: &str) -> Result<Vec<(String, String, String)>> {
    let message = "expected one unambiguous single-line deletion";
    if text.len() > MAX_SCAN_TEXT_BYTES || hunk.len() > MAX_SCAN_TEXT_BYTES {
        return invalid("scan input exceeds maximum size");
    }
    let mut budget = ScanBudget::new();
    let Some(token) = hunk.strip_prefix('-') else {
        return invalid(message);
    };
    if !hunk.starts_with('-')
        || !has_content(token)
        || split_lines_python(token).len() != 1
        || token.contains('\r')
        || token.contains('\n')
    {
        return invalid(message);
    }
    budget.spend(token.len())?;
    if !unique(text, token, &mut budget)? {
        return invalid(message);
    }
    if has_lone_cr(text) {
        return invalid(message);
    }
    budget.spend(text.len())?;
    let Some(position) = text.find(token) else {
        return invalid(message);
    };
    let left = text.get(..position).unwrap_or("");
    let right = text
        .get(position.saturating_add(token.len())..)
        .unwrap_or("");
    let (before, prefix) = match left.rfind('\n') {
        Some(index) => (
            left.get(..index.saturating_add(1)).unwrap_or(""),
            left.get(index.saturating_add(1)..).unwrap_or(""),
        ),
        None => ("", left),
    };
    let (suffix, after) = match right.find('\n') {
        Some(index) => (
            right.get(..index).unwrap_or(""),
            right.get(index.saturating_add(1)..).unwrap_or(""),
        ),
        None => (right, ""),
    };
    let suffix = suffix.strip_suffix('\r').unwrap_or(suffix);

    let heads = [prefix, "", "  ", "\t", "x"];
    let tails = [suffix, "", " ", "\t", " y"];
    let endings = ["\n", "\r\n", ""];
    let mut cases: Vec<(String, String)> = Vec::new();
    let mut index_by_sample: BTreeMap<String, usize> = BTreeMap::new();
    for head in heads {
        for tail in tails {
            for ending in endings {
                let rest = if ending.is_empty() {
                    String::new()
                } else {
                    format!("{ending}{after}")
                };
                let sample = format!("{before}{head}{token}{tail}{rest}");
                if !unique(&sample, token, &mut budget)? {
                    continue;
                }
                let whole = !ending.is_empty() && tail.is_empty() && blank_space_tab(head);
                let expected = if whole {
                    format!("{before}{after}")
                } else {
                    format!("{before}{head}{tail}{rest}")
                };
                if let Some(index) = index_by_sample.get(&sample).copied() {
                    if let Some(slot) = cases.get_mut(index) {
                        slot.1 = expected;
                    }
                } else {
                    index_by_sample.insert(sample.clone(), cases.len());
                    cases.push((sample, expected));
                }
            }
        }
    }
    Ok(cases
        .into_iter()
        .map(|(sample, expected)| (sample, hunk.to_owned(), expected))
        .collect())
}

/// Map aligned outputs to controller case IDs; refused edits are failures.
pub fn grade(cases: &[(String, String, String)], outputs: &Value) -> Result<BTreeMap<usize, bool>> {
    let Some(values) = outputs.as_array() else {
        return invalid("outputs must be an aligned list");
    };
    if values.len() != cases.len() {
        return invalid(if values.len() < cases.len() {
            "zip() argument 2 is shorter than argument 1"
        } else {
            "zip() argument 2 is longer than argument 1"
        });
    }
    let mut results = BTreeMap::new();
    for (index, (case, value)) in cases.iter().zip(values).enumerate() {
        let passed = value.as_str().is_some_and(|text| text == case.2.as_str());
        results.insert(index, passed);
    }
    Ok(results)
}
