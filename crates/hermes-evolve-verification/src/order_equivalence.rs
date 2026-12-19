//! Screen a pytest ordering on both broken and corrected historical sources.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, strict_i64, strict_u64};

const SKIPPED_EVENT: [&str; 2] = ["setup", "skipped"];

fn is_event(events: &Value, phase: &str, outcome: &str) -> bool {
    let Some(outer) = events.as_array() else {
        return false;
    };
    if outer.len() != 1 {
        return false;
    }
    let Some(inner) = outer[0].as_array() else {
        return false;
    };
    inner.len() == 2 && inner[0].as_str() == Some(phase) && inner[1].as_str() == Some(outcome)
}

/// Return node IDs reported as skipped during setup.
pub fn skipped_nodes(row: &Value) -> BTreeSet<String> {
    let mut skipped = BTreeSet::new();
    let Some(nodes) = row.get("nodes").and_then(Value::as_object) else {
        return skipped;
    };
    for (name, events) in nodes {
        if is_event(events, SKIPPED_EVENT[0], SKIPPED_EVENT[1]) {
            skipped.insert(name.clone());
        }
    }
    skipped
}

fn object<'a>(row: &'a Value, message: &str) -> Result<&'a Map<String, Value>> {
    row.as_object()
        .ok_or_else(|| VerificationError::Value(message.to_owned()))
}

/// Validate one trusted pytest report and return its failing node IDs.
pub fn validate_report(row: &Value, skips: bool) -> Result<BTreeSet<String>> {
    if !matches!(row.get("source_unchanged"), Some(Value::Bool(true))) {
        return Err(VerificationError::Value(
            "missing or modified source".to_owned(),
        ));
    }
    let digest = row.get("source_sha256").and_then(Value::as_str);
    if !digest.is_some_and(is_sha256_str) {
        return Err(VerificationError::Value("invalid source digest".to_owned()));
    }
    let Some(nodes) = row.get("nodes").and_then(Value::as_object) else {
        return Err(VerificationError::Value("missing node results".to_owned()));
    };
    if nodes.is_empty() {
        return Err(VerificationError::Value("missing node results".to_owned()));
    }
    let mut failures = BTreeSet::new();
    for (name, events) in nodes {
        if name.trim().is_empty() {
            return Err(VerificationError::Value("missing node ID".to_owned()));
        }
        if is_event(events, "call", "failed") {
            failures.insert(name.clone());
        } else if !(is_event(events, "call", "passed")
            || (skips && is_event(events, SKIPPED_EVENT[0], SKIPPED_EVENT[1])))
        {
            return Err(VerificationError::Value(
                "expected one ordinary call outcome per node".to_owned(),
            ));
        }
    }
    let mut sets: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for key in ["covered", "failed"] {
        let Some(ids) = row.get(key).and_then(Value::as_array) else {
            return Err(VerificationError::Value("invalid node list".to_owned()));
        };
        let mut seen = BTreeSet::new();
        for item in ids {
            let Some(name) = item.as_str() else {
                return Err(VerificationError::Value("invalid node list".to_owned()));
            };
            if !nodes.contains_key(name) || !seen.insert(name.to_owned()) {
                return Err(VerificationError::Value("invalid node list".to_owned()));
            }
        }
        sets.insert(key, seen);
    }
    let covered = sets.get("covered").cloned().unwrap_or_default();
    let failed = sets.get("failed").cloned().unwrap_or_default();
    let actual_failures: BTreeSet<String> = failures.intersection(&covered).cloned().collect();
    if actual_failures != failed {
        return Err(VerificationError::Value(
            "inconsistent covered failures".to_owned(),
        ));
    }
    let exit = row.get("exit").and_then(strict_i64);
    if exit != Some(i64::from(!failures.is_empty())) {
        return Err(VerificationError::Value(
            "inconsistent pytest exit".to_owned(),
        ));
    }
    if row.get("failure_sites").is_some() {
        let Some(sites) = row.get("failure_sites").and_then(Value::as_object) else {
            return Err(VerificationError::Value("invalid failure sites".to_owned()));
        };
        let keys_match =
            sites.len() == failures.len() && failures.iter().all(|name| sites.contains_key(name));
        let values_valid = sites
            .values()
            .all(|value| value.as_str().is_some_and(is_sha256_str));
        if !keys_match || !values_valid {
            return Err(VerificationError::Value("invalid failure sites".to_owned()));
        }
    }
    Ok(failures)
}

fn digest_map_entries(value: Option<&Value>) -> Option<BTreeMap<String, String>> {
    let object = value?.as_object()?;
    let mut output = BTreeMap::new();
    for (key, item) in object {
        let item = item.as_str()?;
        if !is_sha256_str(key) || !is_sha256_str(item) {
            return None;
        }
        output.insert(key.clone(), item.to_owned());
    }
    Some(output)
}

fn fixture_error() -> VerificationError {
    VerificationError::Value(
        "fixture bindings differ or are invalid; freeze fixtures and recollect both runs"
            .to_owned(),
    )
}

fn check_imports_branch(before: &Value, after: &Value) -> Result<()> {
    let before_imports = before.get("imports").and_then(Value::as_object);
    let after_imports = after.get("imports").and_then(Value::as_object);
    let (Some(before_map), Some(after_map)) = (before_imports, after_imports) else {
        return Ok(());
    };
    if digest_map_entries(before.get("imports")).is_none()
        || digest_map_entries(after.get("imports")).is_none()
    {
        return Ok(());
    }
    let before_digest = before
        .get("imports_sha256")
        .and_then(Value::as_str)
        .filter(|text| is_sha256_str(text))
        .ok_or_else(fixture_error)?;
    let after_digest = after
        .get("imports_sha256")
        .and_then(Value::as_str)
        .filter(|text| is_sha256_str(text))
        .ok_or_else(fixture_error)?;
    let same_keys = before_map.len() == after_map.len()
        && before_map.keys().all(|key| after_map.contains_key(key));
    if same_keys && before_digest != after_digest {
        return Err(fixture_error());
    }
    let build = |row: &Value| -> BTreeMap<String, String> {
        let mut merged = digest_map_entries(row.get("runtime_imports")).unwrap_or_default();
        if let Some(imports) = digest_map_entries(row.get("imports")) {
            merged.extend(imports);
        }
        merged
    };
    let before_all = build(before);
    let after_all = build(after);
    for (key, value) in &before_all {
        if let Some(other) = after_all.get(key)
            && other != value
        {
            return Err(VerificationError::Value(
                "local modules both runs loaded differ; declare helpers via --evidence-input"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

fn read_environment_reads(row: &Value) -> Result<BTreeMap<String, String>> {
    let Some(reads) = row.get("environment_reads").and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "missing or invalid environment reads; recollect both runs".to_owned(),
        ));
    };
    let mut output = BTreeMap::new();
    for (key, value) in reads {
        let Some(value) = value.as_str() else {
            return Err(VerificationError::Value(
                "missing or invalid environment reads; recollect both runs".to_owned(),
            ));
        };
        if !is_sha256_str(key) || !is_sha256_str(value) {
            return Err(VerificationError::Value(
                "missing or invalid environment reads; recollect both runs".to_owned(),
            ));
        }
        output.insert(key.clone(), value.to_owned());
    }
    Ok(output)
}

fn check_environment_reads(before: &Value, after: &Value) -> Result<()> {
    if before.get("environment_reads").is_none() && after.get("environment_reads").is_none() {
        return Ok(());
    }
    let left = read_environment_reads(before)?;
    let right = read_environment_reads(after)?;
    for (key, value) in &left {
        if let Some(other) = right.get(key)
            && other != value
        {
            return Err(VerificationError::Value(
                "environment variables read by both runs differ; pin the environment and recollect"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

fn check_runtime_imports(before: &Value, after: &Value) -> Result<()> {
    let relevant = [before, after].iter().any(|row| {
        row.get("imports_sha256").is_some() || row.get("unbound_runtime_imports").is_some()
    });
    if !relevant {
        return Ok(());
    }
    let mut counts = Vec::new();
    for row in [before, after] {
        if row.get("conftest_sha256").is_none() || row.get("imports_sha256").is_none() {
            return Err(VerificationError::Value(
                "missing fixture bindings; recollect both runs".to_owned(),
            ));
        }
        let Some(count) = row.get("unbound_runtime_imports").and_then(strict_u64) else {
            return Err(VerificationError::Value(
                "invalid runtime import count; recollect both runs".to_owned(),
            ));
        };
        counts.push(count);
    }
    let late: Vec<Option<&str>> = [before, after]
        .iter()
        .map(|row| row.get("runtime_imports_sha256").and_then(Value::as_str))
        .collect();
    let maps: Vec<Option<BTreeMap<String, String>>> = [before, after]
        .iter()
        .map(|row| digest_map_entries(row.get("runtime_imports")))
        .collect();
    if counts.iter().any(|count| *count > 0) && maps.iter().all(Option::is_some) {
        let Some(left_map) = maps[0].as_ref() else {
            return Ok(());
        };
        let Some(right_map) = maps[1].as_ref() else {
            return Ok(());
        };
        if u64::try_from(left_map.len()).ok() != Some(counts[0])
            || u64::try_from(right_map.len()).ok() != Some(counts[1])
        {
            return Err(VerificationError::Value(
                "runtime import map does not match its count; recollect both runs".to_owned(),
            ));
        }
        for (key, value) in left_map {
            if let Some(other) = right_map.get(key)
                && other != value
            {
                return Err(VerificationError::Value(
                    "runtime imports both runs loaded differ; declare helpers via --evidence-input"
                        .to_owned(),
                ));
            }
        }
        return Ok(());
    }
    if counts.iter().any(|count| *count > 0) {
        let late_valid = late
            .iter()
            .all(|digest| matches!(digest, Some(text) if is_sha256_str(text)))
            && late[0] == late[1]
            && counts[0] == counts[1];
        if !late_valid {
            return Err(VerificationError::Value(
                "unbound runtime imports; declare helpers via --evidence-input on both runs"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

/// Validate that two reports carry compatible frozen fixture and input bindings.
pub fn check_fixtures(before: &Value, after: &Value) -> Result<()> {
    for key in ["conftest_sha256", "imports_sha256"] {
        if key == "imports_sha256"
            && before.get(key).is_some()
            && after.get(key).is_some()
            && digest_map_entries(before.get("imports")).is_some()
            && digest_map_entries(after.get("imports")).is_some()
        {
            check_imports_branch(before, after)?;
            continue;
        }
        if before.get(key).is_some() || after.get(key).is_some() {
            let digest = before
                .get(key)
                .and_then(Value::as_str)
                .filter(|text| is_sha256_str(text))
                .ok_or_else(fixture_error)?;
            if after.get(key).and_then(Value::as_str) != Some(digest) {
                return Err(fixture_error());
            }
        }
    }
    check_environment_reads(before, after)?;
    check_runtime_imports(before, after)?;
    Ok(())
}

/// Validate runtime and collected-test inventories across reports.
pub fn check_inventory(full: &Value, others: &[&Value]) -> Result<()> {
    for other in others {
        check_fixtures(full, other)?;
    }
    let mut rows: Vec<&Value> = Vec::with_capacity(others.len() + 1);
    rows.push(full);
    rows.extend_from_slice(others);
    if rows.iter().any(|row| row.get("inputs_sha256").is_some()) {
        let digest = full
            .get("inputs_sha256")
            .and_then(Value::as_str)
            .filter(|text| is_sha256_str(text))
            .ok_or_else(|| {
                VerificationError::Value(
                    "missing, invalid or mismatched evidence inputs".to_owned(),
                )
            })?;
        if others
            .iter()
            .any(|row| row.get("inputs_sha256").and_then(Value::as_str) != Some(digest))
        {
            return Err(VerificationError::Value(
                "missing, invalid or mismatched evidence inputs".to_owned(),
            ));
        }
    }
    let modern = rows
        .iter()
        .any(|row| row.get("runtime").is_some() || row.get("test_files").is_some());
    if !modern {
        return Ok(());
    }
    let runtime_error = || {
        VerificationError::Value(
            "expected complete runtime and collected test inventory".to_owned(),
        )
    };
    let Some(runtime) = full.get("runtime").and_then(Value::as_object) else {
        return Err(runtime_error());
    };
    let runtime_fields = ["implementation", "python", "platform", "machine", "pytest"];
    let runtime_ok = runtime.len() == runtime_fields.len()
        && runtime_fields
            .iter()
            .all(|field| runtime.contains_key(*field))
        && runtime
            .values()
            .all(|value| value.as_str().is_some_and(|text| !text.trim().is_empty()));
    if !runtime_ok {
        return Err(runtime_error());
    }
    let Some(files) = full.get("test_files").and_then(Value::as_object) else {
        return Err(runtime_error());
    };
    let Some(nodes) = full.get("nodes").and_then(Value::as_object) else {
        return Err(runtime_error());
    };
    let files_ok = files.len() == nodes.len()
        && nodes.keys().all(|key| files.contains_key(key))
        && files
            .values()
            .all(|value| value.as_str().is_some_and(is_sha256_str));
    if !files_ok {
        return Err(runtime_error());
    }
    let runtime_value = full.get("runtime");
    let files_value = full.get("test_files");
    for other in others {
        if other.get("runtime") != runtime_value || other.get("test_files") != files_value {
            return Err(VerificationError::Value(
                "runtime or collected tests changed across runs".to_owned(),
            ));
        }
    }
    Ok(())
}

fn validate_execution_order(row: &Value) -> Result<()> {
    let Some(nodes) = row.get("nodes").and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "execution order must list each test exactly once".to_owned(),
        ));
    };
    let Some(order) = row.get("execution_order").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "execution order must list each test exactly once".to_owned(),
        ));
    };
    let mut seen = BTreeSet::new();
    for item in order {
        let Some(name) = item.as_str() else {
            return Err(VerificationError::Value(
                "execution order must list each test exactly once".to_owned(),
            ));
        };
        seen.insert(name.to_owned());
    }
    if order.len() != nodes.len()
        || seen.len() != nodes.len()
        || !nodes.keys().all(|key| seen.contains(key))
    {
        return Err(VerificationError::Value(
            "execution order must list each test exactly once".to_owned(),
        ));
    }
    Ok(())
}

fn nodes_map(row: &Value) -> Result<&Map<String, Value>> {
    row.get("nodes")
        .and_then(Value::as_object)
        .ok_or_else(|| VerificationError::Value("missing node results".to_owned()))
}

fn coverage_set(row: &Value) -> BTreeSet<String> {
    row.get("covered")
        .and_then(Value::as_array)
        .map_or_default(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
}

fn failure_sites_map(row: &Value) -> Option<&Map<String, Value>> {
    row.get("failure_sites").and_then(Value::as_object)
}

/// Compare full reports from trusted single-process evidence runs.
pub fn compare(
    broken: &Value,
    fixed: &Value,
    reordered_broken: &Value,
    reordered_fixed: &Value,
) -> Result<Value> {
    compare_with_sites(broken, fixed, reordered_broken, reordered_fixed, false)
}

/// Compare full reports, optionally requiring signed failure sites.
pub fn compare_with_sites(
    broken: &Value,
    fixed: &Value,
    reordered_broken: &Value,
    reordered_fixed: &Value,
    require_sites: bool,
) -> Result<Value> {
    let failures = validate_report(broken, false)?;
    let signed = object(broken, "missing or modified source")?.contains_key("failure_sites");
    if require_sites && !signed {
        return Err(VerificationError::Value("missing failure sites".to_owned()));
    }
    let broken_nodes = nodes_map(broken)?;
    for row in [fixed, reordered_broken, reordered_fixed] {
        validate_report(row, false)?;
        let row_signed = object(row, "missing or modified source")?.contains_key("failure_sites");
        if row_signed != signed {
            return Err(VerificationError::Value(
                "mixed failure site evidence".to_owned(),
            ));
        }
        let nodes = nodes_map(row)?;
        let same_population = nodes.len() == broken_nodes.len()
            && broken_nodes.keys().all(|key| nodes.contains_key(key));
        if !same_population {
            return Err(VerificationError::Value(
                "test population changed".to_owned(),
            ));
        }
    }
    check_inventory(broken, &[fixed, reordered_broken, reordered_fixed])?;
    let rows = [broken, fixed, reordered_broken, reordered_fixed];
    if rows.iter().any(|row| row.get("execution_order").is_some()) {
        for row in rows {
            validate_execution_order(row)?;
        }
        if broken.get("execution_order") != fixed.get("execution_order")
            || reordered_broken.get("execution_order") != reordered_fixed.get("execution_order")
        {
            return Err(VerificationError::Value(
                "broken and fixed controls ran different orders".to_owned(),
            ));
        }
    }
    let broken_covered = coverage_set(broken);
    let fixed_covered = coverage_set(fixed);
    let fixed_exit = fixed.get("exit").and_then(strict_i64);
    let source_differs = broken.get("source_sha256") != fixed.get("source_sha256");
    let valid_regression = !failures.is_empty()
        && fixed_exit == Some(0)
        && failures.is_subset(&broken_covered)
        && failures.is_subset(&fixed_covered)
        && source_differs;
    if !valid_regression {
        return Err(VerificationError::Value(
            "expected a covered regression and a distinct passing fix".to_owned(),
        ));
    }
    let mut result = Map::new();
    let mut any_difference = false;
    for (side, before, after) in [
        ("broken", broken, reordered_broken),
        ("fixed", fixed, reordered_fixed),
    ] {
        if before.get("source_sha256") != after.get("source_sha256") {
            return Err(VerificationError::Value(
                "source changed between orders".to_owned(),
            ));
        }
        let before_nodes = nodes_map(before)?;
        let after_nodes = nodes_map(after)?;
        let mut changed = Vec::new();
        for (name, events) in before_nodes {
            if after_nodes.get(name) != Some(events) {
                changed.push(name.clone());
            }
        }
        changed.sort();
        any_difference |= !changed.is_empty();
        result.insert(format!("{side}_changed"), json!(changed));
        if signed {
            let left = failure_sites_map(before).cloned().unwrap_or_default();
            let right = failure_sites_map(after).cloned().unwrap_or_default();
            let mut site_changes = Vec::new();
            for (name, value) in &left {
                if right.get(name).is_some_and(|other| other != value) {
                    site_changes.push(name.clone());
                }
            }
            site_changes.sort();
            any_difference |= !site_changes.is_empty();
            result.insert(format!("{side}_site_changes"), json!(site_changes));
        }
        let before_coverage = coverage_set(before);
        let after_coverage = coverage_set(after);
        let mut delta: Vec<String> = before_coverage
            .symmetric_difference(&after_coverage)
            .cloned()
            .collect();
        delta.sort();
        any_difference |= !delta.is_empty();
        result.insert(format!("{side}_coverage_delta"), json!(delta));
    }
    result.insert("equivalent".to_owned(), Value::Bool(!any_difference));
    Ok(Value::Object(result))
}
