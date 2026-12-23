//! Compare complete skill outcomes against three matched alternatives.
//!
//! A gain over a weak starting skill can still finish below doing nothing.
//! This reads scores already collected for four matched arms and counts whole
//! scenarios: every variant passed. It can only refuse an edit the skill
//! command already called improved. It makes no external calls.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::is_sha256;
use crate::skill_gate_report::vetoes;

/// Limit of the claim supported by this report.
pub const SCOPE: &str =
    "recorded matched panel only; not a significance test or permission to apply";
/// The four matched arms in report order.
pub const ARMS: [&str; 4] = ["candidate", "current", "absent", "handwritten"];
/// Digest-keyed fields shared by every plan that pins a task set.
pub(crate) const SHARED: [&str; 3] = ["tasks_sha256", "grader_sha256", "settings_sha256"];
const PLAN: [&str; 6] = [
    "tasks_sha256",
    "grader_sha256",
    "settings_sha256",
    "gate_sha256",
    "arms",
    "scenarios",
];
const RESULTS: [&str; 3] = ["tasks_sha256", "grader_sha256", "rows"];
const ROW: [&str; 6] = [
    "task",
    "variant",
    "arm",
    "artifact_sha256",
    "settings_sha256",
    "passed",
];

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

fn python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

fn named(text: &str) -> bool {
    !text.chars().all(python_whitespace)
}

fn exact_fields(object: &Map<String, Value>, fields: &[&str], message: &str) -> Result<()> {
    if object.len() == fields.len() && fields.iter().all(|field| object.contains_key(*field)) {
        Ok(())
    } else {
        Err(value_error(message))
    }
}

/// Validate a matched-baselines plan: digests, arms, and scenario rosters.
pub(crate) fn check_plan(plan: &Value) -> Result<()> {
    let plan = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    exact_fields(plan, &PLAN, "plan has missing or extra fields")?;
    let digests_ok = SHARED
        .iter()
        .all(|field| plan.get(*field).is_some_and(is_sha256))
        && plan.get("gate_sha256").is_some_and(is_sha256);
    if !digests_ok {
        return Err(value_error(
            "plan needs task, grader, settings and gate digests",
        ));
    }
    let arms = plan
        .get("arms")
        .and_then(Value::as_object)
        .filter(|arms| arms.len() == ARMS.len() && ARMS.iter().all(|arm| arms.contains_key(*arm)))
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    if arms.get("absent") != Some(&Value::Null) {
        return Err(value_error("the absent arm must have no artifact"));
    }
    let empty = sha256(b"");
    let mut digests = BTreeSet::new();
    for arm in ["candidate", "current", "handwritten"] {
        let value = arms.get(arm).ok_or_else(|| {
            value_error(
                "candidate, current and handwritten must be three different nonempty skills",
            )
        })?;
        let Some(digest) = value.as_str().filter(|digest| *digest != empty.as_str()) else {
            return Err(value_error(
                "candidate, current and handwritten must be three different nonempty skills",
            ));
        };
        if !is_sha256(value) {
            return Err(value_error(
                "candidate, current and handwritten must be three different nonempty skills",
            ));
        }
        digests.insert(digest);
    }
    if digests.len() != 3 {
        return Err(value_error(
            "candidate, current and handwritten must be three different nonempty skills",
        ));
    }
    let scenarios = plan
        .get("scenarios")
        .and_then(Value::as_object)
        .filter(|scenarios| !scenarios.is_empty() && scenarios.keys().all(|task| named(task)))
        .ok_or_else(|| value_error("plan needs named tasks"))?;
    for variants in scenarios.values() {
        let variants = variants
            .as_array()
            .filter(|variants| !variants.is_empty())
            .ok_or_else(|| value_error("each task needs distinct named variants"))?;
        let mut unique = BTreeSet::new();
        for variant in variants {
            let Some(variant) = variant.as_str().filter(|variant| named(variant)) else {
                return Err(value_error("each task needs distinct named variants"));
            };
            if !unique.insert(variant) {
                return Err(value_error("each task needs distinct named variants"));
            }
        }
    }
    Ok(())
}

fn scenarios(plan: &Map<String, Value>) -> Result<Vec<(String, Vec<String>)>> {
    let scenarios = plan
        .get("scenarios")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs named tasks"))?;
    let mut planned = Vec::with_capacity(scenarios.len());
    for (task, variants) in scenarios {
        let variants = variants
            .as_array()
            .ok_or_else(|| value_error("each task needs distinct named variants"))?;
        let mut names = Vec::with_capacity(variants.len());
        for variant in variants {
            names.push(
                variant
                    .as_str()
                    .ok_or_else(|| value_error("each task needs distinct named variants"))?
                    .to_owned(),
            );
        }
        planned.push((task.clone(), names));
    }
    Ok(planned)
}

fn string_values(values: &[String]) -> Value {
    Value::Array(values.iter().cloned().map(Value::String).collect())
}

/// Compare four matched arms over complete scenarios.
fn collect_result_cells(
    plan_object: &Map<String, Value>,
    arms: &Map<String, Value>,
    results: &Value,
) -> Result<BTreeMap<(String, String, String), Option<bool>>> {
    let results = results
        .as_object()
        .ok_or_else(|| value_error("results have missing or extra fields"))?;
    exact_fields(results, &RESULTS, "results have missing or extra fields")?;
    if results.get("tasks_sha256") != plan_object.get("tasks_sha256")
        || results.get("grader_sha256") != plan_object.get("grader_sha256")
    {
        return Err(value_error("results use another task set or grader"));
    }
    let rows = results
        .get("rows")
        .and_then(Value::as_array)
        .ok_or_else(|| value_error("results need a list of rows"))?;
    let mut cells: BTreeMap<(String, String, String), Option<bool>> = BTreeMap::new();
    for row in rows {
        let row = row
            .as_object()
            .ok_or_else(|| value_error("row has missing or extra fields"))?;
        exact_fields(row, &ROW, "row has missing or extra fields")?;
        let arm = row
            .get("arm")
            .and_then(Value::as_str)
            .filter(|arm| named(arm))
            .ok_or_else(|| value_error("row is unnamed or repeated"))?;
        let task = row
            .get("task")
            .and_then(Value::as_str)
            .filter(|task| named(task))
            .ok_or_else(|| value_error("row is unnamed or repeated"))?;
        let variant = row
            .get("variant")
            .and_then(Value::as_str)
            .filter(|variant| named(variant))
            .ok_or_else(|| value_error("row is unnamed or repeated"))?;
        let key = (arm.to_owned(), task.to_owned(), variant.to_owned());
        if cells.contains_key(&key) {
            return Err(value_error("row is unnamed or repeated"));
        }
        let passed = match row.get("passed") {
            Some(Value::Null) => None,
            Some(Value::Bool(flag)) => Some(*flag),
            _ => return Err(value_error("passed must be true, false or null")),
        };
        if !ARMS.contains(&arm) || row.get("artifact_sha256") != arms.get(arm) {
            return Err(value_error("row used another skill"));
        }
        if row.get("settings_sha256") != plan_object.get("settings_sha256") {
            return Err(value_error("row used other execution settings"));
        }
        cells.insert(key, passed);
    }
    Ok(cells)
}

/// Compare candidate, current, handwritten and absent arms against a pinned plan and gate report.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed, extra, missing,
/// repeated or contradictory evidence, and propagates gate-report refusals.
pub fn compare(plan: &Value, results: &Value, gate: &Value) -> Result<Value> {
    check_plan(plan)?;
    let plan_object = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    let arms = plan_object
        .get("arms")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    let candidate = arms
        .get("candidate")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    let current = arms
        .get("current")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    let mut reasons = vetoes(gate, candidate, current)?;
    let cells = collect_result_cells(plan_object, arms, results)?;

    let planned = scenarios(plan_object)?;
    let mut expected = BTreeSet::new();
    for arm in ARMS {
        for (task, variants) in &planned {
            for variant in variants {
                expected.insert((arm.to_owned(), task.clone(), variant.clone()));
            }
        }
    }
    let actual: BTreeSet<_> = cells.keys().cloned().collect();
    if actual != expected {
        return Err(value_error(
            "every arm must cover exactly the planned tasks and variants",
        ));
    }

    let mut done: BTreeMap<&str, BTreeSet<String>> =
        ARMS.iter().map(|arm| (*arm, BTreeSet::new())).collect();
    let mut unscored: BTreeMap<&str, u64> = ARMS.iter().map(|arm| (*arm, 0)).collect();
    for arm in ARMS {
        for (task, variants) in &planned {
            let complete = variants.iter().all(|variant| {
                cells.get(&(arm.to_owned(), task.clone(), variant.clone())) == Some(&Some(true))
            });
            if complete && let Some(tasks) = done.get_mut(arm) {
                tasks.insert(task.clone());
            }
        }
    }
    for ((arm, _, _), passed) in &cells {
        if passed.is_none()
            && let Some(count) = unscored.get_mut(arm.as_str())
        {
            *count = count.saturating_add(1);
        }
    }

    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    let scenario_count = u64::try_from(planned.len())
        .map_err(|_| value_error("scenario count exceeds the JSON integer range"))?;
    report.insert("scenarios".to_owned(), Value::from(scenario_count));
    let unscored_value = ARMS
        .iter()
        .map(|arm| {
            (
                (*arm).to_owned(),
                Value::from(unscored.get(*arm).copied().unwrap_or(0)),
            )
        })
        .collect::<Map<String, Value>>();
    report.insert("unscored_rows".to_owned(), Value::Object(unscored_value));
    if unscored.values().any(|count| *count > 0) {
        let decision = if reasons.is_empty() {
            "unknown"
        } else {
            "hold"
        };
        reasons.push("unscored rows".to_owned());
        report.insert("decision".to_owned(), Value::from(decision));
        report.insert("reasons".to_owned(), string_values(&reasons));
        report.insert("complete".to_owned(), Value::Null);
        report.insert("against".to_owned(), Value::Null);
        return Ok(Value::Object(report));
    }

    let candidate_done = done
        .get("candidate")
        .ok_or_else(|| value_error("candidate results are missing"))?;
    let mut against = Map::new();
    for arm in ARMS.iter().copied().skip(1) {
        let arm_done = done
            .get(arm)
            .ok_or_else(|| value_error("matched results are missing"))?;
        let gained = candidate_done
            .difference(arm_done)
            .map(|task| Value::String(task.clone()))
            .collect::<Vec<_>>();
        let lost = arm_done
            .difference(candidate_done)
            .map(|task| Value::String(task.clone()))
            .collect::<Vec<_>>();
        let mut entry = Map::new();
        entry.insert("gained".to_owned(), Value::Array(gained));
        entry.insert("lost".to_owned(), Value::Array(lost));
        against.insert(arm.to_owned(), Value::Object(entry));
        if candidate_done.len() <= arm_done.len() {
            reasons.push(format!("does not complete more scenarios than {arm}"));
        }
    }
    let mut complete = Map::new();
    for arm in ARMS {
        let count = done.get(arm).map_or(0, BTreeSet::len);
        let count = u64::try_from(count)
            .map_err(|_| value_error("scenario count exceeds the JSON integer range"))?;
        complete.insert((*arm).to_owned(), Value::from(count));
    }
    report.insert(
        "decision".to_owned(),
        Value::from(if reasons.is_empty() { "clears" } else { "hold" }),
    );
    report.insert("reasons".to_owned(), string_values(&reasons));
    report.insert("complete".to_owned(), Value::Object(complete));
    report.insert("against".to_owned(), Value::Object(against));
    Ok(Value::Object(report))
}
