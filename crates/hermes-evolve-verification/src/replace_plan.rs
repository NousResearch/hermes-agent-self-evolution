//! Derive edit footprints for exact, unique, single-line search-replace. Never edits a file.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use crate::error::{Result, VerificationError};
use crate::interaction_plan::{checked_rows, plan, python_named};

/// Maximum possible texts tracked per line; more than this is treated as unknown.
pub const MAX_TEXTS: usize = 64;

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// One line's possible anchor counts: its minimum, whether it can vary, and
/// whether the line can hold the anchor exactly once.
struct AnchorCounts {
    lowest: usize,
    varies: bool,
    holds_one: bool,
}

fn anchor_counts(texts: &BTreeSet<String>, old: &str) -> AnchorCounts {
    let counts: BTreeSet<usize> = texts.iter().map(|text| text.matches(old).count()).collect();
    AnchorCounts {
        lowest: counts.first().copied().unwrap_or(0),
        varies: counts.len() > 1,
        holds_one: counts.contains(&1),
    }
}

/// Return `(sites, edit rows)` for [`plan`]; sites are one-based line numbers.
///
/// Track every text each line can hold under any subset of the earlier edits. An
/// edit's guard is the lines whose anchor count can vary; it can write a line
/// that may hold the anchor exactly once. An anchor that could be absent makes
/// the edit unknown, because the real tool then tries looser matching.
/// Everything after an unknown edit is unknown.
pub fn footprints(text: &Value, edits: &Value, filename: &Value) -> Result<(Value, Vec<Value>)> {
    let Some(text) = text.as_str() else {
        return Err(value_error("expected text as a string"));
    };
    let edit_rows = checked_rows(edits, &["id", "old", "new"], &[], "edits")?;
    for row in edit_rows {
        let object = row.as_object().ok_or_else(|| {
            value_error("expected exactly ['id', 'new', 'old'] for each of the edits")
        })?;
        let (Some(Value::String(old)), Some(Value::String(new))) =
            (object.get("old"), object.get("new"))
        else {
            return Err(value_error("expected old as nonblank text and new as text"));
        };
        if !python_named(old) {
            return Err(value_error("expected old as nonblank text and new as text"));
        }
        if old == new {
            return Err(value_error("old and new are identical"));
        }
    }
    let mut lines: Vec<BTreeSet<String>> = text
        .split('\n')
        .map(|line| BTreeSet::from([line.to_owned()]))
        .collect();
    let sites: Vec<String> = (1..=lines.len()).map(|line| line.to_string()).collect();
    let mut rows: Vec<Value> = Vec::with_capacity(edit_rows.len());
    let Some(filename) = filename.as_str().filter(|filename| python_named(filename)) else {
        return Err(value_error("expected a nonempty filename"));
    };
    // Whole-file validation (e.g. duplicate TOML keys) can change whether an
    // unrelated line may be written. Opt in only known plain-text targets.
    let mut known = filename
        .rsplit_once('.')
        .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("txt") || ext.eq_ignore_ascii_case("md"))
        && !text.contains('\r');
    for row in edit_rows {
        let object = row.as_object().ok_or_else(|| {
            value_error("expected exactly ['id', 'new', 'old'] for each of the edits")
        })?;
        let id = object.get("id").and_then(Value::as_str).ok_or_else(|| {
            value_error("expected edits IDs as a list of distinct nonempty names")
        })?;
        let old = object
            .get("old")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("expected old as nonblank text and new as text"))?;
        let new = object
            .get("new")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("expected old as nonblank text and new as text"))?;
        let plain = |snippet: &str| {
            !snippet
                .chars()
                .any(|character| matches!(character, '\n' | '\r' | '\\'))
        };
        known = known && plain(old) && plain(new);
        let mut counts = Vec::new();
        if known {
            counts = lines
                .iter()
                .map(|texts| anchor_counts(texts, old))
                .collect();
            known = counts
                .iter()
                .fold(0_usize, |total, count| total.saturating_add(count.lowest))
                >= 1;
        }
        if known {
            let guard: Vec<Value> = sites
                .iter()
                .zip(&counts)
                .filter(|(_, count)| count.varies)
                .map(|(site, _)| Value::String(site.clone()))
                .collect();
            let writes: Vec<Value> = sites
                .iter()
                .zip(&counts)
                .filter(|(_, count)| count.holds_one)
                .map(|(site, _)| Value::String(site.clone()))
                .collect();
            rows.push(json!({"id": id, "reads": [], "guard": guard, "writes": writes}));
            for texts in &mut lines {
                let replaced: Vec<String> = texts
                    .iter()
                    .filter(|possible| possible.matches(old).count() == 1)
                    .map(|possible| possible.replace(old, new))
                    .collect();
                texts.extend(replaced);
            }
            known = lines.iter().map(BTreeSet::len).max().unwrap_or(0) <= MAX_TEXTS;
        } else {
            rows.push(
                json!({"id": id, "reads": "unknown", "writes": "unknown", "guard": "unknown"}),
            );
        }
    }
    let sites = Value::Array(sites.into_iter().map(Value::String).collect());
    Ok((sites, rows))
}

/// Plan builds for ordered search-replace edits; requirements read line numbers of `text`.
pub fn replace_plan(
    filename: &Value,
    text: &Value,
    edits: &Value,
    requirements: &Value,
) -> Result<Value> {
    let (sites, rows) = footprints(text, edits, filename)?;
    plan(&sites, &Value::Array(rows), requirements)
}
