//! Compare trusted pytest snapshots; a match never authorizes skipping tests.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, strict_i64, strict_u64, truthy};
use crate::order_equivalence::{check_inventory, validate_report};

fn validate_collection(collection: &Value) -> Result<()> {
    if !matches!(collection.get("source_unchanged"), Some(Value::Bool(true)))
        || collection.get("exit").and_then(strict_i64) != Some(0)
    {
        return Err(VerificationError::Value(
            "expected successful collection without test calls".to_owned(),
        ));
    }
    let Some(nodes) = collection.get("nodes").and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "expected successful collection without test calls".to_owned(),
        ));
    };
    let empty_list = |key: &str| {
        collection
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
    };
    if !nodes.is_empty()
        || !empty_list("covered")
        || !empty_list("failed")
        || !empty_list("execution_order")
    {
        return Err(VerificationError::Value(
            "expected successful collection without test calls".to_owned(),
        ));
    }
    Ok(())
}

fn validate_digests(row: &Value) -> Result<()> {
    for key in [
        "source_sha256",
        "source_path_sha256",
        "inputs_sha256",
        "invocation_sha256",
        "conftest_sha256",
        "imports_sha256",
    ] {
        let valid = row
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(is_sha256_str);
        if !valid {
            return Err(VerificationError::Value(
                "missing or malformed digest".to_owned(),
            ));
        }
    }
    Ok(())
}

fn ordered_inventory(row: &Value) -> Result<Vec<String>> {
    let Some(order) = row.get("collection_order").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "expected complete ordered inventory".to_owned(),
        ));
    };
    if order.is_empty() || !row.get("runtime").is_some_and(truthy) {
        return Err(VerificationError::Value(
            "expected complete ordered inventory".to_owned(),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut output = Vec::with_capacity(order.len());
    for item in order {
        let Some(name) = item.as_str().filter(|name| !name.trim().is_empty()) else {
            return Err(VerificationError::Value(
                "expected complete ordered inventory".to_owned(),
            ));
        };
        if !seen.insert(name.to_owned()) {
            return Err(VerificationError::Value(
                "expected complete ordered inventory".to_owned(),
            ));
        }
        output.push(name.to_owned());
    }
    Ok(output)
}

fn validate_row(row: &Value) -> Result<Vec<String>> {
    if row
        .get("unbound_runtime_imports")
        .and_then(strict_u64)
        .is_none()
    {
        return Err(VerificationError::Value(
            "expected nonnegative runtime import count".to_owned(),
        ));
    }
    validate_digests(row)?;
    let order = ordered_inventory(row)?;
    let Some(object) = row.as_object() else {
        return Err(VerificationError::Value(
            "expected complete ordered inventory".to_owned(),
        ));
    };
    let mut fake_nodes = Map::new();
    for node in &order {
        fake_nodes.insert(node.clone(), Value::Null);
    }
    let mut fake = object.clone();
    fake.insert("nodes".to_owned(), Value::Object(fake_nodes));
    check_inventory(&Value::Object(fake), &[])?;
    Ok(order)
}

/// Compare a full run with a fresh collect-only snapshot.
pub fn check(report: &Value, collection: &Value) -> Result<Value> {
    let failures = validate_report(report, false)?;
    if !matches!(report.get("collect_only"), Some(Value::Bool(false)))
        || !matches!(collection.get("collect_only"), Some(Value::Bool(true)))
    {
        return Err(VerificationError::Value(
            "expected a run followed by a collect-only snapshot".to_owned(),
        ));
    }
    validate_collection(collection)?;
    validate_row(report)?;
    validate_row(collection)?;
    check_inventory(report, &[])?;
    let fields = [
        "source_path_sha256",
        "source_sha256",
        "inputs_sha256",
        "runtime",
        "test_files",
        "collection_order",
        "invocation_sha256",
        "conftest_sha256",
        "imports_sha256",
    ];
    let mut changed = Vec::new();
    for field in fields {
        if report.get(field) != collection.get(field) {
            changed.push(field);
        }
    }
    if report.get("execution_order") != report.get("collection_order") {
        changed.push("execution_order");
    }
    let report_unbound = report
        .get("unbound_runtime_imports")
        .and_then(strict_u64)
        .unwrap_or(0);
    let collection_unbound = collection
        .get("unbound_runtime_imports")
        .and_then(strict_u64)
        .unwrap_or(0);
    let unbound = report_unbound.saturating_add(collection_unbound);
    let covered = report
        .get("covered")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let hold = !changed.is_empty() || !failures.is_empty() || covered == 0 || unbound > 0;
    Ok(json!({
        "decision": if hold { "hold" } else { "declared_match_only" },
        "unbound_runtime_imports": unbound,
        "changed": changed,
        "failed": failures.len(),
        "covered": covered,
    }))
}
