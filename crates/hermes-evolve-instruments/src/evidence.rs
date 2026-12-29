//! Shared probe-receipt and pytest-report validation helpers.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{
    as_object, field, has_content, invalid, is_clean, is_digest_str, require_digest,
};

/// Identity of one bound probe receipt: check label, contract digest and
/// fixture digest.
pub(crate) type ProbeId = (String, String, String);

/// Validate bound probe receipts from a batch row.
pub(crate) fn bound_probes_row(
    row: &Map<String, Value>,
) -> Result<(BTreeMap<ProbeId, bool>, usize)> {
    let id = row.get("id").unwrap_or(&Value::Null);
    let state = row.get("state").unwrap_or(&Value::Null);
    let probes = row.get("probes");
    let has_checks = row.contains_key("checks");
    bound_probes_parts(id, state, probes, has_checks)
}

/// Validate bound probe receipts from explicit request, state and probe fields.
pub(crate) fn bound_probes_parts(
    id: &Value,
    state: &Value,
    probes: Option<&Value>,
    has_checks: bool,
) -> Result<(BTreeMap<ProbeId, bool>, usize)> {
    let Some(Value::Array(items)) = probes else {
        return invalid("expected probe receipts instead of check labels on every batch");
    };
    if has_checks {
        return invalid("expected probe receipts instead of check labels on every batch");
    }
    let mut outcomes = BTreeMap::new();
    for item in items {
        let probe = as_object(
            item,
            "expected probe receipts instead of check labels on every batch",
        )?;
        let request = field(
            probe,
            "request",
            "probe belongs to another request or snapshot",
        )?;
        let snapshot = field(
            probe,
            "state",
            "probe belongs to another request or snapshot",
        )?;
        if request != id || snapshot != state {
            return invalid("probe belongs to another request or snapshot");
        }
        let check = field(probe, "check", "invalid probe ID or verdict")?;
        let Some(check_text) = check.as_str() else {
            return invalid("invalid probe ID or verdict");
        };
        if check_text.is_empty() || !is_clean(check_text) {
            return invalid("invalid probe ID or verdict");
        }
        let Some(passed) = probe.get("passed").and_then(Value::as_bool) else {
            return invalid("invalid probe ID or verdict");
        };
        let contract = field(probe, "contract", "expected contract and fixture SHA-256")?;
        let fixture = field(probe, "fixture", "expected contract and fixture SHA-256")?;
        let contract = require_digest(contract, "expected contract and fixture SHA-256")?;
        let fixture = require_digest(fixture, "expected contract and fixture SHA-256")?;
        outcomes.insert(
            (
                check_text.to_owned(),
                contract.to_owned(),
                fixture.to_owned(),
            ),
            passed,
        );
    }
    Ok((outcomes, items.len()))
}

/// Validate one pytest report row and return the set of failed node IDs.
pub(crate) fn validate_report(report: &Value, skips: bool) -> Result<BTreeSet<String>> {
    let row = as_object(report, "missing or modified source")?;
    if row.get("source_unchanged") != Some(&Value::Bool(true)) {
        return invalid("missing or modified source");
    }
    let digest = row.get("source_sha256");
    let Some(digest) = digest.and_then(Value::as_str) else {
        return invalid("invalid source digest");
    };
    if !is_digest_str(digest) {
        return invalid("invalid source digest");
    }
    let nodes_value = row.get("nodes");
    let Some(Value::Object(nodes)) = nodes_value else {
        return invalid("missing node results");
    };
    if nodes.is_empty() {
        return invalid("missing node results");
    }
    let mut failures = BTreeSet::new();
    for (name, events) in nodes {
        if !has_content(name) {
            return invalid("missing node ID");
        }
        if event_pair_matches(events, "call", "failed") {
            failures.insert(name.clone());
        } else {
            let passed = event_pair_matches(events, "call", "passed");
            let skipped = skips && event_pair_matches(events, "setup", "skipped");
            if !(passed || skipped) {
                return invalid("expected one ordinary call outcome per node");
            }
        }
    }
    let covered = node_list(row, "covered", nodes)?;
    let failed = node_list(row, "failed", nodes)?;
    let covered_failures: BTreeSet<String> = failures
        .iter()
        .filter(|name| covered.contains(*name))
        .cloned()
        .collect();
    let listed_failures: BTreeSet<String> = failed.into_iter().collect();
    if covered_failures != listed_failures {
        return invalid("inconsistent covered failures");
    }
    let exit = row.get("exit").and_then(Value::as_i64).ok_or_else(|| {
        crate::error::InstrumentsError::Value("inconsistent pytest exit".to_owned())
    })?;
    if exit != i64::from(!failures.is_empty()) {
        return invalid("inconsistent pytest exit");
    }
    if let Some(sites_value) = row.get("failure_sites") {
        let sites = as_object(sites_value, "invalid failure sites")?;
        if !same_keys_set(sites, &failures) {
            return invalid("invalid failure sites");
        }
        for value in sites.values() {
            if !value.as_str().is_some_and(is_digest_str) {
                return invalid("invalid failure sites");
            }
        }
    }
    Ok(failures)
}

/// Return the set of nodes whose only outcome is a setup skip.
pub(crate) fn skipped_nodes(nodes: &Map<String, Value>) -> BTreeSet<String> {
    nodes
        .iter()
        .filter(|(_, events)| event_pair_matches(events, "setup", "skipped"))
        .map(|(name, _)| name.clone())
        .collect()
}

/// Read and validate one node identifier list field.
fn node_list(
    row: &Map<String, Value>,
    key: &str,
    nodes: &Map<String, Value>,
) -> Result<BTreeSet<String>> {
    let Some(Value::Array(items)) = row.get(key) else {
        return invalid("invalid node list");
    };
    let mut seen = BTreeSet::new();
    for item in items {
        let Some(name) = item.as_str() else {
            return invalid("invalid node list");
        };
        if !nodes.contains_key(name) || !seen.insert(name.to_owned()) {
            return invalid("invalid node list");
        }
    }
    Ok(seen)
}

/// Check that a node events value equals one exact two-token outcome pair.
fn event_pair_matches(events: &Value, first: &str, second: &str) -> bool {
    let Some(outer) = events.as_array() else {
        return false;
    };
    if outer.len() != 1 {
        return false;
    }
    let Some(inner) = outer[0].as_array() else {
        return false;
    };
    inner.len() == 2 && inner[0].as_str() == Some(first) && inner[1].as_str() == Some(second)
}

/// Check an object's key set against a string set.
fn same_keys_set(object: &Map<String, Value>, expected: &BTreeSet<String>) -> bool {
    object.len() == expected.len() && expected.iter().all(|key| object.contains_key(key))
}
