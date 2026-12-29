//! Check a frozen pytest node inventory against trusted pipeline receipts.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::error::Result;
use crate::evidence::{skipped_nodes, validate_report};
use crate::value::{as_object, exact_u64, field, has_content, invalid, json_int};

/// Validate one pipeline exit status in the inclusive range 0..=255.
fn status_code(value: &Value, message: &str) -> Result<i64> {
    let code = exact_u64(value, message)?;
    if code > 255 {
        return invalid(message);
    }
    Ok(i64::try_from(code).unwrap_or(255))
}

/// Check required nodes, pytest reports and pipeline exit evidence.
pub fn check(source_sha256: &str, required: &Value, runs: &Value, skips: bool) -> Result<Value> {
    let required_message = "expected distinct required node IDs";
    let Some(required_items) = required.as_array() else {
        return invalid(required_message);
    };
    if required_items.is_empty() {
        return invalid(required_message);
    }
    let mut required_set = BTreeSet::new();
    for item in required_items {
        let Some(name) = item.as_str() else {
            return invalid(required_message);
        };
        if !has_content(name) || !required_set.insert(name.to_owned()) {
            return invalid(required_message);
        }
    }
    let Some(run_items) = runs.as_array() else {
        return invalid("missing pytest evidence");
    };
    if run_items.is_empty() {
        return invalid("missing pytest evidence");
    }
    let mut passed = BTreeSet::new();
    let mut failed = BTreeSet::new();
    let mut masked = 0_i128;
    let mut pipeline_failures = 0_i128;
    for run_value in run_items {
        let Some(run) = run_value.as_object() else {
            return invalid("missing pytest evidence");
        };
        let report_value = field(run, "report", "missing pytest evidence")?;
        let red = validate_report(report_value, skips)?;
        let report = as_object(report_value, "missing or modified source")?;
        if report.get("source_sha256").and_then(Value::as_str) != Some(source_sha256) {
            return invalid("source changed across verification");
        }
        let status_message = "expected shell and pipeline statuses";
        let stages_value = field(run, "stages", status_message)?;
        let shell_value = field(run, "shell_exit", status_message)?;
        let Some(stages) = stages_value.as_array() else {
            return invalid(status_message);
        };
        if stages.is_empty() {
            return invalid(status_message);
        }
        let shell = status_code(shell_value, status_message)?;
        let mut codes = Vec::with_capacity(stages.len());
        for stage in stages {
            codes.push(status_code(stage, status_message)?);
        }
        let pipefail = codes
            .iter()
            .rev()
            .copied()
            .find(|code| *code != 0)
            .unwrap_or(0);
        let report_exit = report.get("exit").and_then(Value::as_i64).unwrap_or(-1);
        let first_stage = codes.first().copied().unwrap_or(-1);
        let last_stage = codes.last().copied().unwrap_or(-1);
        if first_stage != report_exit || (shell != last_stage && shell != pipefail) {
            return invalid("inconsistent pipeline receipt");
        }
        failed.extend(red.iter().cloned());
        let Some(nodes) = report.get("nodes").and_then(Value::as_object) else {
            return invalid("missing node results");
        };
        let skipped = if skips {
            skipped_nodes(nodes)
        } else {
            BTreeSet::new()
        };
        for node in nodes.keys() {
            if !red.contains(node) && !skipped.contains(node) {
                passed.insert(node.clone());
            }
        }
        masked += i128::from(shell == 0 && pipefail != 0);
        pipeline_failures += i128::from(pipefail != 0);
    }
    let missing = required_set
        .iter()
        .filter(|name| !passed.contains(*name) && !failed.contains(*name))
        .count();
    let conflicting = passed.intersection(&failed).count();
    let hold = missing > 0 || !failed.is_empty() || pipeline_failures != 0;
    let mut result = Map::new();
    result.insert(
        "decision".to_owned(),
        Value::String(if hold { "hold" } else { "scope_only" }.to_owned()),
    );
    result.insert(
        "runs".to_owned(),
        json_int(i128::try_from(run_items.len()).unwrap_or(i128::MAX))?,
    );
    result.insert(
        "missing".to_owned(),
        json_int(i128::try_from(missing).unwrap_or(i128::MAX))?,
    );
    result.insert(
        "failed_nodes".to_owned(),
        json_int(i128::try_from(failed.len()).unwrap_or(i128::MAX))?,
    );
    result.insert("masked".to_owned(), json_int(masked)?);
    result.insert(
        "conflicting_nodes".to_owned(),
        json_int(i128::try_from(conflicting).unwrap_or(i128::MAX))?,
    );
    result.insert("pipeline_failures".to_owned(), json_int(pipeline_failures)?);
    Ok(Value::Object(result))
}

/// Check a panel object using the reference keyword names.
pub fn check_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let source = object
        .get("source_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let required = field(object, "required", missing)?;
    let runs = field(object, "runs", missing)?;
    let skips = object
        .get("skips")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    check(source, required, runs, skips)
}
