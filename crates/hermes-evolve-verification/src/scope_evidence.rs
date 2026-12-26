//! Check a frozen pytest node inventory against trusted pipeline receipts.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, strict_i64};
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

fn valid_label(label: &str) -> bool {
    let bytes = label.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 || !bytes[0].is_ascii_lowercase() {
        return false;
    }
    bytes.iter().all(|byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(*byte, b'_' | b'-')
    })
}

fn failed_call(value: &Value) -> bool {
    let Some(outer) = value.as_array() else {
        return false;
    };
    if outer.len() != 1 {
        return false;
    }
    let Some(inner) = outer.first().and_then(Value::as_array) else {
        return false;
    };
    inner.len() == 2
        && inner.first().and_then(Value::as_str) == Some("call")
        && inner.get(1).and_then(Value::as_str) == Some("failed")
}

fn feedback_error() -> VerificationError {
    VerificationError::Value("incomplete public inventory or failed downstream stage".to_owned())
}

/// Return only host-authored labels for failed public cases, never pytest text.
///
/// `visible` is a frozen public node-to-label mapping. Only nodes whose sole
/// call outcome is `failed` produce a label, deduplicated in first-seen order.
/// Tracebacks, parameter values and hidden counts are never returned. When
/// `expected_sites` is supplied it must name one calibrated failure-site
/// digest per public node, and only matching sites produce labels. Missing
/// public cases, stale evidence and failed downstream stages raise.
///
/// `serde_json::Value` object maps are key-sorted, so this adapter cannot
/// observe the caller's declared insertion order; use
/// [`retry_feedback_ordered`] when policy order matters.
pub fn retry_feedback(
    source_sha256: &str,
    run: &Value,
    visible: &Value,
    expected_sites: Option<&Value>,
) -> Result<Vec<String>> {
    let Some(policy) = visible.as_object() else {
        return Err(VerificationError::Value(
            "expected a public node-to-label mapping".to_owned(),
        ));
    };
    let pairs: Vec<(&str, &str)> = policy
        .iter()
        .map(|(node, label)| {
            label
                .as_str()
                .map(|text| (node.as_str(), text))
                .ok_or_else(|| {
                    VerificationError::Value("expected a public node-to-label mapping".to_owned())
                })
        })
        .collect::<Result<Vec<_>>>()?;
    retry_feedback_ordered(source_sha256, run, &pairs, expected_sites)
}

/// Return failed public labels in the exact caller-supplied policy order.
///
/// `visible` names each public node and its host-authored label in declared
/// insertion order. Every label must be a valid host label, duplicate node keys
/// are refused, and only nodes whose sole call outcome is `failed` produce a
/// label. Labels are deduplicated with the first occurrence kept. Tracebacks,
/// parameter values and hidden counts are never returned. When `expected_sites`
/// is supplied it must name one calibrated failure-site digest per public node,
/// and only matching sites produce labels. Missing public cases, stale evidence
/// and failed downstream stages raise.
#[allow(
    clippy::cognitive_complexity,
    clippy::manual_map,
    clippy::option_if_let_else
)]
pub fn retry_feedback_ordered(
    source_sha256: &str,
    run: &Value,
    visible: &[(&str, &str)],
    expected_sites: Option<&Value>,
) -> Result<Vec<String>> {
    let mapping_error =
        || VerificationError::Value("expected a public node-to-label mapping".to_owned());
    let mut unique_nodes = BTreeSet::new();
    for &(node, label) in visible {
        if !valid_label(label) || !unique_nodes.insert(node) {
            return Err(mapping_error());
        }
    }
    let required: Vec<String> = visible.iter().map(|(node, _)| (*node).to_owned()).collect();
    let scope = check(source_sha256, &required, &json!([run.clone()]), false)?;
    let missing = scope
        .get("missing")
        .and_then(Value::as_u64)
        .unwrap_or(u64::MAX);
    let Some(stages) = run.get("stages").and_then(Value::as_array) else {
        return Err(feedback_error());
    };
    if missing > 0
        || stages
            .iter()
            .skip(1)
            .any(|code| strict_i64(code) != Some(0))
    {
        return Err(feedback_error());
    }
    let Some(report) = run.get("report").and_then(Value::as_object) else {
        return Err(feedback_error());
    };
    let Some(nodes) = report.get("nodes").and_then(Value::as_object) else {
        return Err(feedback_error());
    };
    let calibrated = match expected_sites {
        None => None,
        Some(sites) => {
            let Some(expected) = sites.as_object() else {
                return Err(VerificationError::Value(
                    "expected one calibrated failure site per public node".to_owned(),
                ));
            };
            if expected.len() != visible.len()
                || !visible.iter().all(|(node, _)| expected.contains_key(*node))
                || expected
                    .values()
                    .any(|site| !site.as_str().is_some_and(is_sha256_str))
            {
                return Err(VerificationError::Value(
                    "expected one calibrated failure site per public node".to_owned(),
                ));
            }
            let Some(observed) = report.get("failure_sites").and_then(Value::as_object) else {
                return Err(VerificationError::Value(
                    "missing failure site evidence".to_owned(),
                ));
            };
            Some((expected, observed))
        }
    };
    let mut output = Vec::new();
    let mut seen = BTreeSet::new();
    for &(node, label) in visible {
        let failed = nodes.get(node).is_some_and(failed_call);
        let matches_site = match &calibrated {
            None => true,
            Some((expected, observed)) => {
                if failed {
                    let expected_site = expected.get(node).and_then(Value::as_str);
                    let observed_site = observed.get(node).and_then(Value::as_str);
                    if observed_site.is_none() {
                        return Err(VerificationError::Value(
                            "missing failure site evidence".to_owned(),
                        ));
                    }
                    expected_site.is_some() && observed_site == expected_site
                } else {
                    false
                }
            }
        };
        if failed && matches_site && seen.insert(label) {
            output.push(label.to_owned());
        }
    }
    Ok(output)
}
