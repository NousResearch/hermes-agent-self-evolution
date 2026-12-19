//! Frozen punctuation transfer panel for synthetic text round-trip checks.

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_python_src::lexer::{self, BlockKind};
use serde_json::{Map, Value};

use crate::error::Result;
use crate::prose_contrast::contrasts;
use crate::pyjson::json_default;
use crate::pysource::{function_fingerprint, validate_syntax};
use crate::value::{invalid, json_int};

/// Reference Unix timestamp used for timestamp consumer fixtures.
pub const EPOCH: i64 = 1_835_395_402;

/// ASCII punctuation characters in Python `string.punctuation` order.
const PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

/// Build POSIX filename spelling boundary cases.
pub fn filename_boundaries() -> Vec<String> {
    let mut boundaries = Vec::new();
    for (first, second) in [
        ('`', '"'),
        ('`', '\''),
        ('"', '`'),
        ('"', '\''),
        ('\'', '`'),
        ('\'', '"'),
    ] {
        boundaries.push(format!("/board/é ({first} notes {second}).txt"));
    }
    for stem in ["é notes", "notes"] {
        for mark in PUNCTUATION.chars() {
            if mark != '/' {
                boundaries.push(format!("/board/{stem}{mark}"));
            }
        }
    }
    boundaries
}

/// Insert one roster row if its key is new, preserving first insertion order.
fn insert_row(
    rows: &mut Vec<(String, String)>,
    positions: &mut BTreeMap<(String, String), usize>,
    kind: &str,
    text: String,
) {
    let key = (kind.to_owned(), text);
    if !positions.contains_key(&key) {
        let index = rows.len();
        positions.insert(key.clone(), index);
        rows.push(key);
    }
}

/// Return the deterministic ordered roster of consumer and text pairs.
pub fn roster() -> Vec<(String, String)> {
    let mut rows: Vec<(String, String)> = Vec::new();
    let mut positions: BTreeMap<(String, String), usize> = BTreeMap::new();
    for word in ["then", "check", "review", "attach"] {
        let pattern = format!("{{STAMP}} {word} notes");
        for (left, right) in contrasts(&pattern) {
            for template in [left, right] {
                let body = template.strip_prefix("{STAMP} ").unwrap_or(&template);
                insert_row(&mut rows, &mut positions, "timestamp", body.to_owned());
                if !body.contains('/') {
                    let compact = body.replace(' ', "");
                    for name in [body.to_owned(), compact] {
                        let text = format!("/board/{name}.txt");
                        insert_row(&mut rows, &mut positions, "file", text);
                    }
                }
            }
        }
    }
    rows
}

/// Grade observed consumer results against the frozen roster.
pub fn grade(observed: &BTreeMap<(String, String), Value>) -> Result<Value> {
    let roster_keys: BTreeSet<(String, String)> = roster().into_iter().collect();
    let observed_keys: BTreeSet<(String, String)> = observed.keys().cloned().collect();
    if roster_keys != observed_keys {
        return invalid("missing or unexpected round-trip keys");
    }
    let mut timestamp_failures = 0_i128;
    let mut file_failures = 0_i128;
    for ((kind, text), result) in observed {
        let ok = if kind == "timestamp" {
            let expected = Value::Array(vec![
                Value::String(text.clone()),
                Value::from(EPOCH),
                Value::Bool(true),
            ]);
            *result == expected
        } else if kind == "file" {
            let expected = Value::Array(vec![Value::Array(vec![
                Value::String(kind.clone()),
                Value::String(text.clone()),
                Value::Bool(true),
                Value::Bool(true),
                Value::Bool(true),
            ])]);
            *result == expected
        } else {
            false
        };
        if !ok {
            if kind == "timestamp" {
                timestamp_failures += 1;
            } else {
                file_failures += 1;
            }
        }
    }
    let mut failures = Map::new();
    failures.insert("timestamp".to_owned(), json_int(timestamp_failures)?);
    failures.insert("file".to_owned(), json_int(file_failures)?);
    Ok(Value::Object(failures))
}

/// Return the entry point names tracked for one consumer kind.
fn entry_names(kind: &str) -> Option<&'static [&'static str]> {
    match kind {
        "file" => Some(&["format_reference_value", "parse_context_references"]),
        "timestamp" => Some(&[
            "render_user_content_with_timestamp",
            "strip_leading_message_timestamps",
        ]),
        _ => None,
    }
}

/// Fingerprint the tracked top-level functions of one module source.
fn module_functions(source: &str, names: &[&str]) -> Result<BTreeMap<String, String>> {
    validate_syntax(source)?;
    let tokens = lexer::scan(source);
    let blocks = lexer::scan_blocks(source);
    let tracked: BTreeSet<&str> = names.iter().copied().collect();
    let mut functions = BTreeMap::new();
    for block in &blocks {
        if block.indent != 0
            || block.kind != BlockKind::Function
            || !tracked.contains(block.name.as_str())
        {
            continue;
        }
        if functions.contains_key(&block.name) {
            return invalid("duplicate entry point");
        }
        let fingerprint = function_fingerprint(source, &tokens, block, true);
        functions.insert(block.name.clone(), fingerprint);
    }
    if functions.keys().len() != tracked.len()
        || !functions.keys().all(|name| tracked.contains(name.as_str()))
    {
        return invalid("missing entry point");
    }
    Ok(functions)
}

/// Annotate function fingerprints with their entry-point names.
fn signature(functions: &BTreeMap<String, String>) -> String {
    functions
        .iter()
        .map(|(name, fingerprint)| format!("{name}={fingerprint}"))
        .collect::<Vec<String>>()
        .join("|")
}

/// Summarize variation across one fixed ordered panel of module sources.
pub fn history_support(kind: &str, rows: &[(String, Value)]) -> Result<Value> {
    let Some(names) = entry_names(kind) else {
        return invalid("unknown consumer");
    };
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    let mut signatures: BTreeSet<String> = BTreeSet::new();
    let mut width: Option<usize> = None;
    for (source, outputs) in rows {
        let Some(items) = outputs.as_array() else {
            return invalid("need module text and nonempty observations");
        };
        if items.is_empty() {
            return invalid("need module text and nonempty observations");
        }
        if let Some(expected_width) = width
            && items.len() != expected_width
        {
            return invalid("panel width changed");
        }
        width = Some(items.len());
        let vector = json_default(outputs)?;
        if let Some(existing) = seen.get(source) {
            if *existing != vector {
                return invalid("same source produced conflicting observations");
            }
            continue;
        }
        seen.insert(source.clone(), vector);
        let functions = module_functions(source, names)?;
        signatures.insert(signature(&functions));
    }
    if seen.is_empty() {
        return invalid("empty history");
    }
    let behaviors: BTreeSet<&String> = seen.values().collect();
    let mut result = Map::new();
    result.insert(
        "modules".to_owned(),
        json_int(i128::try_from(seen.len()).unwrap_or(i128::MAX))?,
    );
    result.insert(
        "entry_points".to_owned(),
        json_int(i128::try_from(signatures.len()).unwrap_or(i128::MAX))?,
    );
    result.insert(
        "behaviors".to_owned(),
        json_int(i128::try_from(behaviors.len()).unwrap_or(i128::MAX))?,
    );
    Ok(Value::Object(result))
}

/// Summarize history rows supplied as a JSON array of `[source, outputs]` pairs.
pub fn history_support_json(kind: &str, rows: &Value) -> Result<Value> {
    let Some(items) = rows.as_array() else {
        return invalid("need module text and nonempty observations");
    };
    let mut parsed = Vec::with_capacity(items.len());
    for item in items {
        let message = "need module text and nonempty observations";
        let Some(row) = item.as_array() else {
            return invalid(message);
        };
        if row.len() != 2 {
            return invalid(message);
        }
        let Some(source) = row[0].as_str() else {
            return invalid(message);
        };
        if !row[1].is_array() {
            return invalid(message);
        }
        parsed.push((source.to_owned(), row[1].clone()));
    }
    history_support(kind, &parsed)
}

/// Parse JSON observations for the complete roster into keyed results.
pub fn parse_observed(entries: &Value) -> Result<BTreeMap<(String, String), Value>> {
    let Some(items) = entries.as_array() else {
        return invalid("missing or unexpected round-trip keys");
    };
    let mut observed = BTreeMap::new();
    for item in items {
        let Some(row) = item.as_array() else {
            return invalid("missing or unexpected round-trip keys");
        };
        if row.len() != 3 {
            return invalid("missing or unexpected round-trip keys");
        }
        let Some(kind) = row[0].as_str() else {
            return invalid("missing or unexpected round-trip keys");
        };
        let Some(text) = row[1].as_str() else {
            return invalid("missing or unexpected round-trip keys");
        };
        observed.insert((kind.to_owned(), text.to_owned()), row[2].clone());
    }
    Ok(observed)
}

/// Grade observed results supplied as JSON `[kind, text, result]` triples.
pub fn grade_json(observed: &Value) -> Result<Value> {
    let parsed = parse_observed(observed)?;
    grade(&parsed)
}
