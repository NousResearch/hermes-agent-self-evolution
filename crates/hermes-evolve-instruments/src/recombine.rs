//! Propose Python repair variants without importing or executing any input.

use std::collections::BTreeMap;

use crate::error::{InstrumentsError, Result};
use crate::pysource::{assignment_value_spans, call_string_spans, validate_syntax};
use crate::value::invalid;

/// Recorded value spans for one binding or call argument key.
type ValueSpans = BTreeMap<String, Vec<(usize, usize)>>;

/// One stale donor value eligible for restoration.
struct StaleValue {
    /// Binding or call argument key.
    name: String,
    /// Start byte inside the donor source.
    start: usize,
    /// End byte inside the donor source.
    end: usize,
    /// Replacement bytes from the current source.
    replacement: Vec<u8>,
}

/// Collect assignment and call-argument value spans keyed like the reference.
fn values(source: &str) -> ValueSpans {
    let mut map: ValueSpans = BTreeMap::new();
    for (name, span) in assignment_value_spans(source) {
        map.entry(name).or_default().push((span.start, span.end));
    }
    for (key, span) in call_string_spans(source) {
        map.entry(key).or_default().push((span.start, span.end));
    }
    map
}

/// Return a bounded byte slice, failing closed on stale offsets.
fn slice(bytes: &[u8], start: usize, end: usize) -> Result<&[u8]> {
    if start > end {
        return Err(InstrumentsError::Value("invalid value span".to_owned()));
    }
    bytes
        .get(start..end)
        .ok_or_else(|| InstrumentsError::Value("invalid value span".to_owned()))
}

/// Return true when a scanned Python source text passes structural checks.
fn syntax_ok(text: &str) -> bool {
    if text.contains('\0') {
        return false;
    }
    validate_syntax(text).is_ok()
}

/// Apply one group of replacements in a single linear pass.
fn apply_group(data: &[u8], stale: &[StaleValue], group: &[usize]) -> Vec<u8> {
    let mut items: Vec<&StaleValue> = group.iter().filter_map(|index| stale.get(*index)).collect();
    items.sort_by_key(|item| item.start);
    let extra = items.iter().fold(0_usize, |total, item| {
        let removed = item.end.saturating_sub(item.start);
        total.saturating_add(item.replacement.len().saturating_sub(removed))
    });
    let mut result = Vec::with_capacity(data.len().saturating_add(extra));
    let mut cursor = 0_usize;
    for item in items {
        if item.start < cursor || item.start > item.end || item.end > data.len() {
            continue;
        }
        if let Some(gap) = data.get(cursor..item.start) {
            result.extend_from_slice(gap);
        }
        result.extend_from_slice(&item.replacement);
        cursor = item.end;
    }
    if let Some(tail) = data.get(cursor..) {
        result.extend_from_slice(tail);
    }
    result
}

/// Yield restored names and repaired source text for stale donor values.
///
/// The limit bounds attempts, not just successful proposals.
pub fn proposals(
    base: &str,
    current: &str,
    donor: &str,
    limit: usize,
) -> Result<Vec<(Vec<String>, String)>> {
    if limit < 1 {
        return invalid("positive attempt limit required");
    }
    if base == donor || current == donor {
        return Ok(Vec::new());
    }
    if base.contains('\r') || current.contains('\r') || donor.contains('\r') {
        return invalid("normalize newlines to LF first");
    }
    let old = values(base);
    let live = values(current);
    let patch = values(donor);
    let original = base.as_bytes();
    let latest = current.as_bytes();
    let data = donor.as_bytes();
    let mut stale: Vec<StaleValue> = Vec::new();
    for (name, spans) in &patch {
        let Some(live_spans) = live.get(name) else {
            continue;
        };
        if live_spans.len() != 1 {
            continue;
        }
        let Some(old_spans) = old.get(name) else {
            continue;
        };
        let Some(&(live_start, live_end)) = live_spans.first() else {
            continue;
        };
        let replacement = slice(latest, live_start, live_end)?.to_vec();
        if !name.contains(':') && (spans.len() != 1 || old_spans.len() != 1) {
            continue;
        }
        let old_values: Vec<&[u8]> = old_spans
            .iter()
            .filter_map(|&(start, end)| slice(original, start, end).ok())
            .collect();
        let mut matches = Vec::new();
        for &(start, end) in spans {
            let value = slice(data, start, end)?;
            if old_values.contains(&value) {
                matches.push((start, end));
            }
        }
        if matches.len() == 1
            && let Some(&(start, end)) = matches.first()
            && slice(data, start, end)? != replacement.as_slice()
        {
            stale.push(StaleValue {
                name: name.clone(),
                start,
                end,
                replacement,
            });
        }
    }
    stale.sort_by_key(|item| item.start);
    let mut output = Vec::new();
    let mut remaining = limit;
    let sizes: &[usize] = if stale.len() > 1 {
        &[1, stale.len()]
    } else {
        &[1]
    };
    for &size in sizes {
        if size == 1 {
            for index in 0..stale.len() {
                if remaining == 0 {
                    return Ok(output);
                }
                remaining -= 1;
                let group = [index];
                if let Some(proposal) = build_proposal(&stale, &group, data, latest)? {
                    output.push(proposal);
                }
            }
        } else if stale.len() > 1 {
            if remaining == 0 {
                return Ok(output);
            }
            remaining -= 1;
            let group: Vec<usize> = (0..stale.len()).collect();
            if let Some(proposal) = build_proposal(&stale, &group, data, latest)? {
                output.push(proposal);
            }
        }
    }
    Ok(output)
}

/// Build and syntax-check one proposal group.
#[allow(clippy::unnecessary_wraps)]
fn build_proposal(
    stale: &[StaleValue],
    group: &[usize],
    data: &[u8],
    latest: &[u8],
) -> Result<Option<(Vec<String>, String)>> {
    let bytes = apply_group(data, stale, group);
    if bytes == latest {
        return Ok(None);
    }
    let Ok(text) = String::from_utf8(bytes) else {
        return Ok(None);
    };
    if !syntax_ok(&text) {
        return Ok(None);
    }
    let names: Vec<String> = group
        .iter()
        .filter_map(|index| stale.get(*index))
        .map(|item| item.name.clone())
        .collect();
    Ok(Some((names, text)))
}
