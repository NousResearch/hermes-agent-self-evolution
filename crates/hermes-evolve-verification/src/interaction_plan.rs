//! Plan which edits each requirement must be tested with. Never runs or grades a build.
//!
//! Edits are listed in application order. An edit matters if it may write
//! something the requirement reads, or something a later edit that matters
//! reads. An edit's optional `guard` lists the sites deciding whether it
//! applies; when it refuses, it changes nothing. Each guarded edit also gets
//! the earlier edits needed to find out whether it applies in the full build.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::py_string_list_repr;

/// One edit's parsed footprint; `None` fields mean the list may be incomplete.
struct Step {
    /// Declared edit identifier in application order.
    name: String,
    /// Sites the edit may read, guard sites included; `None` when unknown.
    reads: Option<BTreeSet<String>>,
    /// Sites the edit may write; `None` when unknown.
    writes: Option<BTreeSet<String>>,
}

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// Return whether Python's `str.strip()` would leave the text nonempty.
pub(crate) fn python_named(text: &str) -> bool {
    !text
        .chars()
        .all(|character| character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}'))
}

/// Validate a list of distinct nonempty names, optionally allowing the empty list.
fn name_set(value: &Value, what: &str, allow_empty: bool) -> Result<BTreeSet<String>> {
    let error = || {
        value_error(format!(
            "expected {what} as a list of distinct nonempty names"
        ))
    };
    let Some(items) = value.as_array() else {
        return Err(error());
    };
    if items.is_empty() && !allow_empty {
        return Err(error());
    }
    let mut found = BTreeSet::new();
    for item in items {
        let Some(name) = item.as_str().filter(|name| python_named(name)) else {
            return Err(error());
        };
        if !found.insert(name.to_owned()) {
            return Err(error());
        }
    }
    Ok(found)
}

/// Validate a nonempty list of row objects with the required fields, optional
/// extras, and distinct nonempty IDs, and return it unchanged.
pub(crate) fn checked_rows<'a>(
    value: &'a Value,
    required: &[&str],
    optional: &[&str],
    what: &str,
) -> Result<&'a [Value]> {
    let Some(rows) = value.as_array().filter(|rows| !rows.is_empty()) else {
        return Err(value_error(format!("expected a nonempty list of {what}")));
    };
    for row in rows {
        let shaped = row.as_object().is_some_and(|object| {
            object.len() <= required.len() + optional.len()
                && required.iter().all(|field| object.contains_key(*field))
                && object
                    .keys()
                    .all(|key| required.contains(&key.as_str()) || optional.contains(&key.as_str()))
        });
        if !shaped {
            let mut listed = required.to_vec();
            listed.sort_unstable();
            let spelled: Vec<String> = listed.iter().map(|field| (*field).to_owned()).collect();
            return Err(value_error(format!(
                "expected exactly {} for each of the {what}",
                py_string_list_repr(&spelled)
            )));
        }
    }
    let ids = Value::Array(
        rows.iter()
            .map(|row| {
                row.as_object()
                    .and_then(|object| object.get("id"))
                    .cloned()
                    .unwrap_or(Value::Null)
            })
            .collect(),
    );
    name_set(&ids, &format!("{what} IDs"), false)?;
    Ok(rows)
}

/// Validate one footprint: `None` when it names a declared unknown, otherwise
/// the declared names, which must all appear in `known`.
fn footprint(
    value: &Value,
    what: &str,
    allowed: &[&str],
    known: &BTreeSet<String>,
    allow_empty: bool,
) -> Result<Option<BTreeSet<String>>> {
    if let Some(text) = value.as_str()
        && allowed.contains(&text)
    {
        return Ok(None);
    }
    let found = name_set(value, what, allow_empty)?;
    if !found.is_subset(known) {
        return Err(value_error(format!(
            "{what} names a site missing from sites"
        )));
    }
    Ok(Some(found))
}

/// Edits of `earlier` that can influence `live`, or all of them when that is
/// unknown. An unknown edit can influence anything, so it keeps every peer.
fn project(earlier: &[Step], live: Option<&BTreeSet<String>>) -> Vec<String> {
    let names = || {
        earlier
            .iter()
            .map(|step| step.name.clone())
            .collect::<Vec<_>>()
    };
    let Some(live) = live else {
        return names();
    };
    let mut needed = Vec::new();
    let mut live = live.clone();
    for step in earlier.iter().rev() {
        match (&step.reads, &step.writes) {
            (Some(reads), Some(writes)) => {
                if !writes.is_disjoint(&live) {
                    needed.push(step.name.clone());
                    live.extend(reads.iter().cloned());
                }
            }
            _ => return names(),
        }
    }
    needed.reverse();
    needed
}

fn string_array(names: &[String]) -> Value {
    Value::Array(
        names
            .iter()
            .map(|name| Value::String(name.clone()))
            .collect(),
    )
}

type GuardMap = BTreeMap<String, Option<BTreeSet<String>>>;
type ParsedSteps = (Vec<Step>, GuardMap);

/// Parse the declared edits into steps in application order, collecting each
/// guarded edit's guard footprint by edit id.
fn parse_steps(known: &BTreeSet<String>, edits: &Value) -> Result<ParsedSteps> {
    let edit_rows = checked_rows(edits, &["id", "reads", "writes"], &["guard"], "edits")?;
    let mut guards = BTreeMap::new();
    let mut steps = Vec::with_capacity(edit_rows.len());
    for row in edit_rows {
        let object = row.as_object().ok_or_else(|| {
            value_error("expected exactly ['id', 'reads', 'writes'] for each of the edits")
        })?;
        let id = object
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("expected edits IDs as a list of distinct nonempty names"))?
            .to_owned();
        let reads = footprint(
            object.get("reads").unwrap_or(&Value::Null),
            "edit reads",
            &["unknown"],
            known,
            true,
        )?;
        let guard = match object.get("guard") {
            Some(given) => {
                let guard = footprint(given, "edit guard", &["unknown"], known, true)?;
                guards.insert(id.clone(), guard.clone());
                Some(guard)
            }
            None => None,
        };
        // A guarded edit is unknown as soon as either its reads or its guard is.
        let guarded = guard.is_some();
        let reads = match (reads, guard) {
            (Some(reads), None) => Some(reads),
            (Some(reads), Some(Some(guard))) => Some(reads.union(&guard).cloned().collect()),
            _ => None,
        };
        // Only a guarded edit may write nothing: it can be one that never applies.
        let writes = footprint(
            object.get("writes").unwrap_or(&Value::Null),
            "edit writes",
            &["unknown"],
            known,
            guarded,
        )?;
        steps.push(Step {
            name: id,
            reads,
            writes,
        });
    }
    Ok((steps, guards))
}

/// Return each requirement's smallest sufficient build for the declared footprints.
///
/// The panel names `sites`, `edits` in application order, and `requirements`.
/// Every list may spell `"unknown"`, and a requirement's reads may spell
/// `"shared-budget"` for size, time, token or call limits. Edits may add a
/// `guard` listing the sites deciding whether they apply.
pub fn plan(sites: &Value, edits: &Value, requirements: &Value) -> Result<Value> {
    let known = name_set(sites, "sites", false)?;
    let (steps, guards) = parse_steps(&known, edits)?;
    let order: Vec<String> = steps.iter().map(|step| step.name.clone()).collect();
    let unknown: Vec<String> = steps
        .iter()
        .filter(|step| step.reads.is_none() || step.writes.is_none())
        .map(|step| step.name.clone())
        .collect();
    let any_unknown = !unknown.is_empty();

    let requirement_rows = checked_rows(requirements, &["id", "reads"], &[], "requirements")?;
    let mut builds: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    let mut index: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    let mut forced = BTreeMap::new();
    for row in requirement_rows {
        let object = row.as_object().ok_or_else(|| {
            value_error("expected exactly ['id', 'reads'] for each of the requirements")
        })?;
        let id = object
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                value_error("expected requirements IDs as a list of distinct nonempty names")
            })?
            .to_owned();
        let reads = object.get("reads").unwrap_or(&Value::Null);
        let live = footprint(
            reads,
            "requirement reads",
            &["unknown", "shared-budget"],
            &known,
            false,
        )?;
        if live.is_none() || any_unknown {
            let reason = if live.is_none() {
                reads.as_str().unwrap_or("unknown").to_owned()
            } else {
                "unknown-edit".to_owned()
            };
            forced.insert(id.clone(), reason);
        }
        let needed = project(&steps, live.as_ref());
        let slot = if let Some(&slot) = index.get(&needed) {
            slot
        } else {
            let slot = builds.len();
            builds.push((needed.clone(), Vec::new()));
            index.insert(needed, slot);
            slot
        };
        builds
            .get_mut(slot)
            .ok_or_else(|| value_error("build index is malformed"))?
            .1
            .push(id);
    }
    let full_build_required = builds.iter().any(|(needed, _)| needed == &order);
    let mut result = Map::new();
    result.insert("decision".to_owned(), json!("plan_only"));
    result.insert(
        "builds".to_owned(),
        Value::Array(
            builds
                .iter()
                .map(|(edits, ids)| {
                    json!({
                        "edits": string_array(edits),
                        "requirements": string_array(ids),
                    })
                })
                .collect(),
        ),
    );
    result.insert("full_build".to_owned(), string_array(&order));
    result.insert("full_build_required".to_owned(), json!(full_build_required));
    result.insert(
        "forced_full".to_owned(),
        Value::Object(
            forced
                .iter()
                .map(|(id, reason)| (id.clone(), Value::String(reason.clone())))
                .collect(),
        ),
    );
    result.insert("unknown_edits".to_owned(), string_array(&unknown));
    if !guards.is_empty() {
        let mut applicability = Vec::new();
        for (position, name) in order.iter().enumerate() {
            if let Some(guard) = guards.get(name) {
                applicability.push(json!({
                    "edit": Value::String(name.clone()),
                    "after": string_array(&project(&steps[..position], guard.as_ref())),
                }));
            }
        }
        result.insert("applicability".to_owned(), Value::Array(applicability));
    }
    Ok(Value::Object(result))
}
