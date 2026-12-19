//! Standalone scratch probe and offline same-action comparison for trusted workers.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::{Map, Value};

use crate::error::Result;
use crate::fsutil::{create_probe_file, python_temp_available, shell_temp_dir};
use crate::value::{as_object, exact_bool, invalid, json_int, keys_equal, require_digest};

/// Probe the scratch capabilities available to the current process.
pub fn measure() -> Value {
    let cwd = create_probe_file(Path::new(".")).is_some();
    let python_temp = python_temp_available();
    let mktemp = create_probe_file(&shell_temp_dir()).is_some();
    let mut result = Map::new();
    result.insert("cwd".to_owned(), Value::Bool(cwd));
    result.insert("python_temp".to_owned(), Value::Bool(python_temp));
    result.insert("mktemp".to_owned(), Value::Bool(mktemp));
    Value::Object(result)
}

/// Validate three replay digests and a boolean outcome, returning the key.
fn identity(row: &Value) -> Result<Vec<String>> {
    let message = "expected three digests and a boolean outcome";
    let Some(object) = row.as_object() else {
        return invalid(message);
    };
    if !keys_equal(object, &["action", "fixture", "grader", "passed"]) {
        return invalid(message);
    }
    let passed = object
        .get("passed")
        .ok_or_else(|| crate::error::InstrumentsError::Value(message.to_owned()))?;
    exact_bool(passed, message)?;
    let mut key = Vec::with_capacity(3);
    for field in ["action", "fixture", "grader"] {
        let value = object
            .get(field)
            .ok_or_else(|| crate::error::InstrumentsError::Value(message.to_owned()))?;
        key.push(require_digest(value, "invalid replay digest")?.to_owned());
    }
    Ok(key)
}

/// Validate one scratch capability probe.
fn validate_probe(value: &Value) -> Result<(bool, bool, bool)> {
    let message = "expected complete scratch measurements";
    let Some(object) = value.as_object() else {
        return invalid(message);
    };
    if !keys_equal(object, &["cwd", "python_temp", "mktemp"]) {
        return invalid(message);
    }
    let cwd = object
        .get("cwd")
        .ok_or_else(|| crate::error::InstrumentsError::Value(message.to_owned()))?;
    let python_temp = object
        .get("python_temp")
        .ok_or_else(|| crate::error::InstrumentsError::Value(message.to_owned()))?;
    let mktemp = object
        .get("mktemp")
        .ok_or_else(|| crate::error::InstrumentsError::Value(message.to_owned()))?;
    Ok((
        exact_bool(cwd, message)?,
        exact_bool(python_temp, message)?,
        exact_bool(mktemp, message)?,
    ))
}

/// Compare scratch capability probes and same-action replays.
///
/// Pass `pairs` as `None` when the replay panel is absent, or as `Some(value)`
/// for an explicit replay list or rejected null.
pub fn compare(reference: &Value, trial: &Value, pairs: Option<&Value>) -> Result<Value> {
    let (ref_cwd, ref_python, ref_mktemp) = validate_probe(reference)?;
    let (trial_cwd, trial_python, trial_mktemp) = validate_probe(trial)?;
    let capabilities = [
        ("cwd", ref_cwd, trial_cwd),
        ("mktemp", ref_mktemp, trial_mktemp),
        ("python_temp", ref_python, trial_python),
    ];
    let mut missing = Vec::new();
    let mut extra = Vec::new();
    for (name, reference_value, trial_value) in capabilities {
        if reference_value && !trial_value {
            missing.push(Value::String(name.to_owned()));
        }
        if trial_value && !reference_value {
            extra.push(Value::String(name.to_owned()));
        }
    }
    let mut reference_only = 0_i128;
    let mut trial_only = 0_i128;
    let mut both_failed = 0_i128;
    let mut both_passed = 0_i128;
    let mut decision = "preflight_only";
    if let Some(pairs_value) = pairs {
        let Some(items) = pairs_value.as_array() else {
            return invalid("expected nonempty replay panel");
        };
        if items.is_empty() {
            return invalid("expected nonempty replay panel");
        }
        decision = "matched_only";
        let mut seen: BTreeSet<Vec<String>> = BTreeSet::new();
        for pair_value in items {
            let Some(pair) = pair_value.as_object() else {
                return invalid("expected paired receipts");
            };
            if !keys_equal(pair, &["reference", "trial"]) {
                return invalid("expected paired receipts");
            }
            let Some(first) = pair.get("reference") else {
                return invalid("expected paired receipts");
            };
            let Some(second) = pair.get("trial") else {
                return invalid("expected paired receipts");
            };
            let first_key = identity(first)?;
            let second_key = identity(second)?;
            if first_key != second_key || !seen.insert(first_key) {
                return invalid("mismatched or duplicate replay");
            }
            let first_passed = first
                .get("passed")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let second_passed = second
                .get("passed")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if first_passed == second_passed {
                if first_passed {
                    both_passed += 1;
                } else {
                    both_failed += 1;
                }
            } else if first_passed {
                reference_only += 1;
            } else {
                trial_only += 1;
            }
        }
    }
    if !missing.is_empty() || !extra.is_empty() || reference_only > 0 || trial_only > 0 {
        decision = "hold";
    }
    let mut result = Map::new();
    result.insert("decision".to_owned(), Value::String(decision.to_owned()));
    result.insert("missing".to_owned(), Value::Array(missing));
    result.insert("extra".to_owned(), Value::Array(extra));
    result.insert("reference_only".to_owned(), json_int(reference_only)?);
    result.insert("trial_only".to_owned(), json_int(trial_only)?);
    result.insert("both_failed".to_owned(), json_int(both_failed)?);
    result.insert("both_passed".to_owned(), json_int(both_passed)?);
    Ok(Value::Object(result))
}

/// Compare a panel object while distinguishing absent from explicit pairs.
pub fn compare_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let reference = object
        .get("reference")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let trial = object
        .get("trial")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let pairs = object.get("pairs");
    compare(reference, trial, pairs)
}
