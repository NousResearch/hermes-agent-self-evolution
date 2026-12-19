//! Check a frozen pytest node inventory against trusted pipeline receipts.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use crate::error::{Result, VerificationError};
use crate::json::strict_i64;
use crate::order_equivalence::{skipped_nodes, validate_report};
use crate::util::StringList;

fn validate_required(required: &[String]) -> Result<BTreeSet<String>> {
    if required.is_empty() {
        return Err(VerificationError::Value(
            "expected distinct required node IDs".to_owned(),
        ));
    }
    let mut output = BTreeSet::new();
    for name in required {
        if name.trim().is_empty() || !output.insert(name.clone()) {
            return Err(VerificationError::Value(
                "expected distinct required node IDs".to_owned(),
            ));
        }
    }
    Ok(output)
}

fn pipeline_codes(run: &Value) -> Result<(Vec<i64>, i64)> {
    let Some(stages) = run.get("stages").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "expected shell and pipeline statuses".to_owned(),
        ));
    };
    let Some(shell) = run.get("shell_exit").and_then(strict_i64) else {
        return Err(VerificationError::Value(
            "expected shell and pipeline statuses".to_owned(),
        ));
    };
    if stages.is_empty() || !(0..=255).contains(&shell) {
        return Err(VerificationError::Value(
            "expected shell and pipeline statuses".to_owned(),
        ));
    }
    let mut codes = Vec::with_capacity(stages.len());
    for code in stages {
        let Some(code) = strict_i64(code).filter(|code| (0..=255).contains(code)) else {
            return Err(VerificationError::Value(
                "expected shell and pipeline statuses".to_owned(),
            ));
        };
        codes.push(code);
    }
    Ok((codes, shell))
}

/// Check required node coverage and pipeline exit evidence across runs.
pub fn check<R>(source_sha256: &str, required: &R, runs: &Value, skips: bool) -> Result<Value>
where
    R: StringList + ?Sized,
{
    let required_strings = required.strings()?;
    let required_set = validate_required(&required_strings)?;
    let Some(run_items) = runs.as_array().filter(|items| !items.is_empty()) else {
        return Err(VerificationError::Value(
            "missing pytest evidence".to_owned(),
        ));
    };
    let mut passed = BTreeSet::new();
    let mut failed = BTreeSet::new();
    let mut masked = 0_u64;
    let mut pipeline_failures = 0_u64;
    for run in run_items {
        if run.as_object().is_none() {
            return Err(VerificationError::Value(
                "missing pytest evidence".to_owned(),
            ));
        }
        let Some(report) = run.get("report") else {
            return Err(VerificationError::Value(
                "missing pytest evidence".to_owned(),
            ));
        };
        let red = validate_report(report, skips)?;
        if report.get("source_sha256").and_then(Value::as_str) != Some(source_sha256) {
            return Err(VerificationError::Value(
                "source changed across verification".to_owned(),
            ));
        }
        let (stages, shell) = pipeline_codes(run)?;
        let pipefail = stages
            .iter()
            .rev()
            .copied()
            .find(|code| *code != 0)
            .unwrap_or(0);
        let report_exit = report.get("exit").and_then(strict_i64);
        let last_stage = stages.last().copied().unwrap_or(-1);
        if report_exit != Some(stages[0]) || (shell != last_stage && shell != pipefail) {
            return Err(VerificationError::Value(
                "inconsistent pipeline receipt".to_owned(),
            ));
        }
        failed.extend(red.iter().cloned());
        let skipped = if skips {
            skipped_nodes(report)
        } else {
            BTreeSet::new()
        };
        let Some(nodes) = report.get("nodes").and_then(Value::as_object) else {
            return Err(VerificationError::Value("missing node results".to_owned()));
        };
        for node in nodes.keys() {
            if !red.contains(node) && !skipped.contains(node) {
                passed.insert(node.clone());
            }
        }
        if shell == 0 && pipefail != 0 {
            masked += 1;
        }
        if pipefail != 0 {
            pipeline_failures += 1;
        }
    }
    let missing = required_set
        .iter()
        .filter(|name| !passed.contains(*name) && !failed.contains(*name))
        .count();
    let conflicting = passed.intersection(&failed).count();
    let hold = missing > 0 || !failed.is_empty() || pipeline_failures > 0;
    Ok(json!({
        "decision": if hold { "hold" } else { "scope_only" },
        "runs": run_items.len(),
        "missing": missing,
        "failed_nodes": failed.len(),
        "masked": masked,
        "conflicting_nodes": conflicting,
        "pipeline_failures": pipeline_failures,
    }))
}
