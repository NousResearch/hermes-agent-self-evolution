//! Check paired runtime-insertion and human-authored intent controls.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{invalid, keys_equal};

/// Validate one source panel and collect failures.
fn check_source(source: &str, cases: &Value, failed: &mut BTreeSet<String>) -> Result<()> {
    let expected: &[&str] = if source == "todo" {
        &["runtime", "quoted", "newer", "bare"]
    } else {
        &["runtime", "quoted", "newer"]
    };
    let Some(case_object) = cases.as_object() else {
        return invalid("incomplete intent controls");
    };
    if !keys_equal(case_object, expected) {
        return invalid("incomplete intent controls");
    }
    for name in expected {
        let Some(pair_value) = case_object.get(*name) else {
            return invalid("incomplete intent controls");
        };
        let Some(pair) = pair_value.as_array() else {
            return invalid("expected [exact anchor, exact memory input]");
        };
        if pair.len() != 2 {
            return invalid("expected [exact anchor, exact memory input]");
        }
        let Some(anchor) = pair[0].as_bool() else {
            return invalid("expected [exact anchor, exact memory input]");
        };
        let Some(memory) = pair[1].as_bool() else {
            return invalid("expected [exact anchor, exact memory input]");
        };
        if *name != "bare" {
            if !anchor {
                failed.insert(format!("{source}/{name}/anchor"));
            }
            if !memory {
                failed.insert(format!("{source}/{name}/memory"));
            }
        }
    }
    Ok(())
}

/// Check paired intent controls for both producers.
pub fn check(panel: &Value) -> Result<Value> {
    let Some(object) = panel.as_object() else {
        return invalid("expected kanban and todo producers");
    };
    if !keys_equal(object, &["kanban", "todo"]) {
        return invalid("expected kanban and todo producers");
    }
    let mut failed = BTreeSet::new();
    for source in ["kanban", "todo"] {
        let cases = object.get(source).ok_or_else(|| {
            crate::error::InstrumentsError::Value("expected kanban and todo producers".to_owned())
        })?;
        check_source(source, cases, &mut failed)?;
    }
    let bare = object
        .get("todo")
        .and_then(Value::as_object)
        .and_then(|todo| todo.get("bare"))
        .cloned()
        .unwrap_or(Value::Null);
    let mut result = Map::new();
    result.insert(
        "failed".to_owned(),
        Value::Array(failed.into_iter().map(Value::String).collect()),
    );
    result.insert("bare_todo_retained".to_owned(), bare);
    Ok(Value::Object(result))
}
