//! Compare trusted, isolated pytest runs against a predeclared repair contract.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, strict_i64};
use crate::order_equivalence::{check_fixtures, skipped_nodes};
use crate::scope_evidence;
use crate::util::StringList;

const RUNTIME_FIELDS: [&str; 5] = ["implementation", "python", "platform", "machine", "pytest"];

fn call_event(outcome: &str) -> Value {
    Value::Array(vec![Value::Array(vec![
        Value::String("call".to_owned()),
        Value::String(outcome.to_owned()),
    ])])
}

fn passed_event() -> Value {
    call_event("passed")
}

fn failed_event() -> Value {
    call_event("failed")
}

fn is_failed(events: &Value) -> bool {
    events == &failed_event()
}

fn report_of<'a>(run: &'a Value, message: &str) -> Result<&'a Value> {
    run.get("report")
        .ok_or_else(|| VerificationError::Value(message.to_owned()))
}

fn check_runtime(before: &Value, after: &Value) -> Result<()> {
    let error = || {
        VerificationError::Value(
            "missing or mismatched runtime; recollect both reports on the same runner".to_owned(),
        )
    };
    let Some(runtime) = before.get("runtime").and_then(Value::as_object) else {
        return Err(error());
    };
    let fields_ok = runtime.len() == RUNTIME_FIELDS.len()
        && RUNTIME_FIELDS
            .iter()
            .all(|field| runtime.contains_key(*field))
        && runtime
            .values()
            .all(|value| value.as_str().is_some_and(|text| !text.trim().is_empty()));
    if !fields_ok || before.get("runtime") != after.get("runtime") {
        return Err(error());
    }
    Ok(())
}

fn check_inputs(before: &Value, after: &Value) -> Result<()> {
    if before.get("inputs_sha256").is_none() && after.get("inputs_sha256").is_none() {
        return Ok(());
    }
    let error = || {
        VerificationError::Value(
            "missing, invalid or mismatched evidence inputs; freeze the same files on both sides"
                .to_owned(),
        )
    };
    let digest = before
        .get("inputs_sha256")
        .and_then(Value::as_str)
        .filter(|text| is_sha256_str(text))
        .ok_or_else(error)?;
    if after.get("inputs_sha256").and_then(Value::as_str) != Some(digest) {
        return Err(error());
    }
    Ok(())
}

fn check_orders(report: &Value) -> Result<Vec<String>> {
    let error = || {
        VerificationError::Value(
            "missing or invalid test file digests; recollect both reports".to_owned(),
        )
    };
    let Some(order) = report.get("execution_order").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "inconsistent execution order".to_owned(),
        ));
    };
    let Some(nodes) = report.get("nodes").and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "inconsistent execution order".to_owned(),
        ));
    };
    let mut ordered = Vec::with_capacity(order.len());
    for item in order {
        let Some(name) = item.as_str() else {
            return Err(VerificationError::Value(
                "inconsistent execution order".to_owned(),
            ));
        };
        ordered.push(name.to_owned());
    }
    let mut sorted_order = ordered.clone();
    sorted_order.sort();
    let mut sorted_nodes: Vec<String> = nodes.keys().cloned().collect();
    sorted_nodes.sort();
    if sorted_order != sorted_nodes {
        return Err(VerificationError::Value(
            "inconsistent execution order".to_owned(),
        ));
    }
    let Some(files) = report.get("test_files").and_then(Value::as_object) else {
        return Err(error());
    };
    for node in &ordered {
        let valid = files
            .get(node)
            .and_then(Value::as_str)
            .is_some_and(is_sha256_str);
        if !valid {
            return Err(error());
        }
    }
    Ok(ordered)
}

fn pair_scope(required: &[String], baseline: &Value, candidate: &Value) -> Result<Value> {
    let before = report_of(baseline, "missing report")?;
    let after = report_of(candidate, "missing report")?;
    check_runtime(before, after)?;
    check_inputs(before, after)?;
    check_fixtures(before, after)?;
    let skipped = if before.get("nodes").and_then(Value::as_object).is_some() {
        skipped_nodes(before)
    } else {
        BTreeSet::new()
    };
    if after.get("nodes").and_then(Value::as_object).is_some() && skipped_nodes(after) != skipped {
        return Err(VerificationError::Value(
            "skipped nodes differ between runs".to_owned(),
        ));
    }
    let filtered: Vec<String> = required
        .iter()
        .filter(|name| !skipped.contains(*name))
        .cloned()
        .collect();
    let mut scopes = Vec::new();
    for run in [baseline, candidate] {
        let report = report_of(run, "missing report")?;
        let Some(source) = report.get("source_sha256").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "source changed across verification".to_owned(),
            ));
        };
        let runs_value = Value::Array(vec![run.clone()]);
        let scope = scope_evidence::check(source, &filtered, &runs_value, true)?;
        check_orders(report)?;
        scopes.push(scope);
    }
    let before_nodes = before
        .get("nodes")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let after_nodes = after
        .get("nodes")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let before_files = before.get("test_files").and_then(Value::as_object);
    let after_files = after.get("test_files").and_then(Value::as_object);
    for node in before_nodes.keys() {
        if !after_nodes.contains_key(node) {
            continue;
        }
        let left = before_files.and_then(|files| files.get(node));
        let right = after_files.and_then(|files| files.get(node));
        if left != right {
            return Err(VerificationError::Value(
                "test file changed; compare both sources against the same frozen tests".to_owned(),
            ));
        }
    }
    scopes
        .get(1)
        .cloned()
        .ok_or_else(|| VerificationError::Value("missing candidate scope".to_owned()))
}

fn targets_set(
    targets: &[String],
    inventory: &BTreeSet<String>,
    kind: &str,
) -> Result<BTreeSet<String>> {
    let error = || {
        VerificationError::Value(format!(
            "expected distinct {kind} IDs from required inventory"
        ))
    };
    if targets.is_empty() {
        return Err(error());
    }
    let mut output = BTreeSet::new();
    for target in targets {
        if !inventory.contains(target) || !output.insert(target.clone()) {
            return Err(error());
        }
    }
    Ok(output)
}

/// The recorded events of a test that skipped in setup, so it ran nothing.
fn setup_skipped_event() -> Value {
    Value::Array(vec![Value::Array(vec![
        Value::String("setup".to_owned()),
        Value::String("skipped".to_owned()),
    ])])
}

/// Validate a declared `require_observed` panel value against the required
/// inventory: a nonempty list of distinct known IDs.
fn observed_set(require_observed: &Value, required: &BTreeSet<String>) -> Result<BTreeSet<String>> {
    let error = || {
        VerificationError::Value(
            "expected distinct require_observed IDs from required inventory".to_owned(),
        )
    };
    let Some(items) = require_observed.as_array() else {
        return Err(error());
    };
    let mut names = Vec::with_capacity(items.len());
    for item in items {
        names.push(item.as_str().ok_or_else(error)?.to_owned());
    }
    targets_set(&names, required, "require_observed")
}

/// Count the setup-skipped nodes within the one supplied run, whichever of
/// the broken, fixed, or control runs it is.
fn setup_skipped_count(run: &Value) -> Result<usize> {
    let nodes = run
        .get("report")
        .and_then(|report| report.get("nodes"))
        .and_then(Value::as_object)
        .ok_or_else(|| VerificationError::Value("missing node results".to_owned()))?;
    let skipped_event = setup_skipped_event();
    Ok(nodes
        .values()
        .filter(|events| *events == &skipped_event)
        .count())
}

fn string_set(value: Option<&Value>) -> BTreeSet<String> {
    value.and_then(Value::as_array).map_or_default(|items| {
        items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    })
}

/// Compare a red baseline and proposed repair against a predeclared contract.
pub fn compare<S1, S2>(
    required: &S1,
    targets: &S2,
    baseline: &Value,
    candidate: &Value,
) -> Result<Value>
where
    S1: StringList + ?Sized,
    S2: StringList + ?Sized,
{
    compare_observed(required, targets, baseline, candidate, None)
}

/// Compare a red baseline and proposed repair against a predeclared contract
/// that may name required tests which must run, not skip, in the candidate.
///
/// `require_observed` is the raw panel value: `None` names no policy, while a
/// present value must be a nonempty list of distinct IDs from the required
/// inventory. Any named test that the candidate skipped or never collected
/// holds the repair and is counted in `unobserved`.
pub fn compare_observed<S1, S2>(
    required: &S1,
    targets: &S2,
    baseline: &Value,
    candidate: &Value,
    require_observed: Option<&Value>,
) -> Result<Value>
where
    S1: StringList + ?Sized,
    S2: StringList + ?Sized,
{
    let required_list = required.strings()?;
    let target_list = targets.strings()?;
    let scope = pair_scope(&required_list, baseline, candidate)?;
    let before = report_of(baseline, "missing report")?;
    let after = report_of(candidate, "missing report")?;
    let required_set: BTreeSet<String> = required_list.iter().cloned().collect();
    let skipped = skipped_nodes(before);
    let inventory: BTreeSet<String> = required_set.difference(&skipped).cloned().collect();
    let red = targets_set(&target_list, &inventory, "target")?;
    let Some(before_nodes) = before.get("nodes").and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "baseline must reproduce only the covered targets with clean downstream stages"
                .to_owned(),
        ));
    };
    let nodes_match = before_nodes.len() == required_set.len()
        && required_set
            .iter()
            .all(|name| before_nodes.contains_key(name));
    let before_failed = string_set(before.get("failed"));
    let passed_events = passed_event();
    let non_target_clean = inventory
        .difference(&red)
        .all(|node| before_nodes.get(node) == Some(&passed_events));
    let baseline_stages = baseline
        .get("stages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let clean_stages = baseline_stages
        .iter()
        .skip(1)
        .all(|code| code.as_i64() == Some(0));
    if !nodes_match || before_failed != red || !non_target_clean || !clean_stages {
        return Err(VerificationError::Value(
            "baseline must reproduce only the covered targets with clean downstream stages"
                .to_owned(),
        ));
    }
    let Some(after_nodes) = after.get("nodes").and_then(Value::as_object) else {
        return Err(VerificationError::Value("missing node results".to_owned()));
    };
    let failed: BTreeSet<String> = after_nodes
        .iter()
        .filter_map(|(name, events)| {
            if is_failed(events) {
                Some(name.clone())
            } else {
                None
            }
        })
        .collect();
    let order_changed = before.get("execution_order") != after.get("execution_order");
    let unresolved = red.intersection(&failed).count();
    let regressions = inventory
        .difference(&red)
        .filter(|name| failed.contains(*name))
        .count();
    let extra = after_nodes
        .keys()
        .filter(|name| !required_set.contains(*name))
        .count();
    let before_covered = string_set(before.get("covered"));
    let after_covered = string_set(after.get("covered"));
    let lost_coverage = before_covered.difference(&after_covered).count();
    let same_source = before.get("source_sha256") == after.get("source_sha256");
    let mut result = scope.as_object().cloned().unwrap_or_default();
    result.insert("order_changed".to_owned(), Value::Bool(order_changed));
    result.insert("unresolved".to_owned(), json!(unresolved));
    result.insert("regressions".to_owned(), json!(regressions));
    result.insert("extra".to_owned(), json!(extra));
    // Required, but ran on neither side.
    result.insert("skipped".to_owned(), json!(skipped.len()));
    result.insert("lost_coverage".to_owned(), json!(lost_coverage));
    result.insert("same_source".to_owned(), Value::Bool(same_source));
    let mut unobserved = 0_usize;
    if let Some(value) = require_observed {
        let critical = observed_set(value, &required_set)?;
        let after_skipped = skipped_nodes(after);
        unobserved = critical
            .iter()
            .filter(|node| !after_nodes.contains_key(*node) || after_skipped.contains(*node))
            .count();
        result.insert("unobserved".to_owned(), json!(unobserved));
    }
    let scope_only = result.get("decision").and_then(Value::as_str) == Some("scope_only");
    let decision =
        if scope_only && !order_changed && unobserved == 0 && lost_coverage == 0 && !same_source {
            "repair_only"
        } else {
            "hold"
        };
    result.insert("decision".to_owned(), Value::String(decision.to_owned()));
    Ok(Value::Object(result))
}

fn report_list(run: &Value, field: &str) -> Result<Vec<String>> {
    report_of(run, "missing report")?
        .get(field)
        .ok_or_else(|| VerificationError::Value(format!("missing report field {field}")))?
        .strings()
}

fn pair_grade(broken: &Value, candidate: &Value, policy: Option<&Value>) -> Result<Value> {
    let required = report_list(candidate, "collection_order")?;
    let targets = report_list(broken, "failed")?;
    let outcome = match compare_observed(&required, &targets, broken, candidate, policy) {
        Ok(result) => {
            let decision = result
                .get("decision")
                .and_then(Value::as_str)
                .ok_or_else(|| VerificationError::Value("missing grading decision".to_owned()))?;
            let exit = i32::from(decision != "repair_only");
            json!({"exit": exit, "decision": decision})
        }
        Err(error) => json!({"exit": error.exit_code(), "decision": error.to_string()}),
    };
    Ok(outcome)
}

fn complete_inventory(broken: &Value, fixed: &Value, control: &Value) -> Result<bool> {
    let mut inventory = report_list(broken, "collection_order")?;
    inventory.sort();
    for run in [broken, fixed, control] {
        for field in ["collection_order", "execution_order"] {
            let mut actual = report_list(run, field)?;
            actual.sort();
            if actual != inventory {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn shell_exit(run: &Value) -> Result<i64> {
    run.get("shell_exit")
        .and_then(strict_i64)
        .ok_or_else(|| VerificationError::Value("expected shell and pipeline statuses".to_owned()))
}

/// Grade trusted broken, fixed and unchanged-control receipts from one Git repair.
///
/// The caller owns checkout execution and evidence artifacts. Grading uses each
/// candidate's collected tests, never an execution shortened by fail-fast.
pub fn grade_git_pair(broken: &Value, fixed: &Value, control: &Value) -> Result<Value> {
    grade_git_pair_observed(broken, fixed, control, &[])
}

/// Grade a Git repair pair whose contract names required tests that must
/// run, not skip, for credit.
///
/// A named ID missing from any run's collection (a typo, or a whole module
/// that skipped itself) is refused, because `skipped` cannot count it. The
/// report lists the named tests that some run skipped in `unobserved` and
/// does not credit the fix.
pub fn grade_git_pair_observed(
    broken: &Value,
    fixed: &Value,
    control: &Value,
    require_observed: &[String],
) -> Result<Value> {
    let runs = [("broken", broken), ("fixed", fixed), ("control", control)];
    for (tag, run) in runs {
        // A typo, a deselected test or a module-level skip leaves no node to
        // report as skipped.
        let collected: BTreeSet<String> =
            report_list(run, "collection_order")?.into_iter().collect();
        let unknown: Vec<&String> = require_observed
            .iter()
            .filter(|node| !collected.contains(*node))
            .collect();
        if !unknown.is_empty() {
            let listed = unknown
                .iter()
                .map(|node| format!("'{node}'"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(VerificationError::Value(format!(
                "{tag}: --require-observed tests not collected: [{listed}]"
            )));
        }
    }
    let policy = if require_observed.is_empty() {
        None
    } else {
        let mut names = require_observed.to_vec();
        names.sort();
        names.dedup();
        Some(Value::Array(names.into_iter().map(Value::String).collect()))
    };
    let failing_before = report_list(broken, "failed")?;
    let fixed_nodes = report_list(fixed, "execution_order")?.len();
    let exits = json!({
        "broken": shell_exit(broken)?,
        "fixed": shell_exit(fixed)?,
        "control": shell_exit(control)?,
    });
    // Counted in nodes, but setup skipped them: they checked nothing.
    let skipped = json!({
        "broken": setup_skipped_count(broken)?,
        "fixed": setup_skipped_count(fixed)?,
        "control": setup_skipped_count(control)?,
    });
    let fix_result = pair_grade(broken, fixed, policy.as_ref())?;
    let control_stages = control.get("stages").and_then(Value::as_array);
    let control_stages_clean = control_stages.is_some_and(|stages| {
        stages
            .iter()
            .skip(1)
            .all(|code| strict_i64(code) == Some(0))
    });
    let control_pytest_exit_valid = control_stages
        .and_then(|stages| stages.first())
        .and_then(strict_i64)
        .is_some_and(|code| matches!(code, 0 | 1));
    let control_result = if control_stages_clean && control_pytest_exit_valid {
        pair_grade(broken, control, None)?
    } else {
        json!({
            "exit": 2,
            "decision": "control must have pytest exit 0 or 1 and clean downstream stages",
        })
    };
    let complete = complete_inventory(broken, fixed, control)?;
    let control_reproduced = control_stages_clean
        && control_pytest_exit_valid
        && control_result == json!({"exit": 1, "decision": "hold"})
        && report_of(control, "missing report")?.get("nodes")
            == report_of(broken, "missing report")?.get("nodes");
    let credited = complete
        && control_reproduced
        && fix_result == json!({"exit": 0, "decision": "repair_only"});
    let mut result = json!({
        "nodes": fixed_nodes,
        "failing_before": failing_before,
        "exits": exits,
        "skipped": skipped,
        "fix": fix_result,
        "control": control_result,
        "control_reproduced": control_reproduced,
        "credited": credited,
    });
    if let Some(names) = policy.as_ref().and_then(Value::as_array) {
        let skipped_event = setup_skipped_event();
        let unobserved: Vec<Value> = names
            .iter()
            .filter(|node| {
                runs.iter().any(|(_, run)| {
                    let events = run
                        .get("report")
                        .and_then(|report| report.get("nodes"))
                        .and_then(Value::as_object)
                        .and_then(|nodes| nodes.get(node.as_str().unwrap_or_default()));
                    events.is_none_or(|events| events == &skipped_event)
                })
            })
            .cloned()
            .collect();
        if let Some(object) = result.as_object_mut() {
            object.insert("unobserved".to_owned(), Value::Array(unobserved));
        }
    }
    Ok(result)
}

/// Screen a proposed suite, not a proposed repair, against frozen faults.
pub fn fault_panel<S>(
    required: &S,
    reference_sha256: &str,
    runtime: &Value,
    faults: &Value,
    reference: &Value,
    runs: &Value,
) -> Result<Value>
where
    S: StringList + ?Sized,
{
    let required_list = required.strings()?;
    let reference_runs = Value::Array(vec![reference.clone()]);
    let clean = scope_evidence::check(reference_sha256, &required_list, &reference_runs, false)?;
    let gold = report_of(reference, "missing report")?;
    if gold.get("runtime") != Some(runtime) {
        return Err(VerificationError::Value(
            "runtime differs from calibrated fault panel".to_owned(),
        ));
    }
    let expected_order = Value::Array(required_list.iter().cloned().map(Value::String).collect());
    let clean_ok = clean.get("decision").and_then(Value::as_str) == Some("scope_only");
    let ordered = gold.get("execution_order") == Some(&expected_order);
    if !clean_ok || !ordered {
        return Err(VerificationError::Value(
            "reference must pass the complete ordered suite".to_owned(),
        ));
    }
    let Some(fault_map) = faults.as_object().filter(|map| !map.is_empty()) else {
        return Err(VerificationError::Value(
            "expected one run per distinct frozen fault".to_owned(),
        ));
    };
    let Some(run_items) = runs.as_array() else {
        return Err(VerificationError::Value(
            "expected one run per distinct frozen fault".to_owned(),
        ));
    };
    if fault_map.contains_key(reference_sha256) || run_items.len() != fault_map.len() {
        return Err(VerificationError::Value(
            "expected one run per distinct frozen fault".to_owned(),
        ));
    }
    let required_set: BTreeSet<String> = required_list.iter().cloned().collect();
    let gold_covered = string_set(gold.get("covered"));
    let mut seen = BTreeSet::new();
    let mut missed = 0_u64;
    let mut off_target = 0_u64;
    for run in run_items {
        pair_scope(&required_list, run, reference)?;
        let report = report_of(run, "missing report")?;
        let Some(digest) = report.get("source_sha256").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "unexpected fault, duplicate, order change or pipeline failure".to_owned(),
            ));
        };
        let stages = run
            .get("stages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let downstream_clean = stages.iter().skip(1).all(|code| code.as_i64() == Some(0));
        let unexpected = !fault_map.contains_key(digest)
            || !seen.insert(digest.to_owned())
            || report.get("execution_order") != Some(&expected_order)
            || !downstream_clean;
        if unexpected {
            return Err(VerificationError::Value(
                "unexpected fault, duplicate, order change or pipeline failure".to_owned(),
            ));
        }
        let Some(target_value) = fault_map.get(digest) else {
            return Err(VerificationError::Value(
                "expected distinct target IDs from required inventory".to_owned(),
            ));
        };
        let expected_targets = target_value.strings()?;
        let expected = targets_set(&expected_targets, &required_set, "target")?;
        let failed: BTreeSet<String> = report
            .get("nodes")
            .and_then(Value::as_object)
            .map_or_default(|nodes| {
                nodes
                    .iter()
                    .filter_map(|(name, events)| {
                        if is_failed(events) {
                            Some(name.clone())
                        } else {
                            None
                        }
                    })
                    .collect()
            });
        if failed.is_empty() {
            missed += 1;
        } else {
            let report_failed = string_set(report.get("failed"));
            if failed != expected || report_failed != expected || !expected.is_subset(&gold_covered)
            {
                off_target += 1;
            }
        }
    }
    let total = u64::try_from(run_items.len()).unwrap_or(u64::MAX);
    let detected = total.saturating_sub(missed).saturating_sub(off_target);
    let hold = missed > 0 || off_target > 0;
    Ok(json!({
        "decision": if hold { "hold" } else { "panel_only" },
        "detected": detected,
        "missed": missed,
        "off_target": off_target,
    }))
}
