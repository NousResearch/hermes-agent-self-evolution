//! Bound one paired contrast on a development pilot without dropping an assigned pair.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::{Result, VerificationError};
use crate::json::is_sha256;

/// Limit of the claim supported by this report.
pub const SCOPE: &str =
    "recorded development panel only; not a causal, delivered-skill, transfer or promotion result";

const PLAN_FIELDS: [&str; 8] = [
    "freeze_sha256",
    "grader_sha256",
    "cases",
    "models",
    "arms",
    "treatment",
    "control",
    "rows",
];
const VERDICT_FIELDS: [&str; 6] = [
    "kind",
    "freeze_sha256",
    "seal",
    "cached",
    "grader_sha256",
    "episodes",
];
const ROW_FIELDS: [&str; 8] = [
    "id", "case", "model", "arm", "ended", "refusal", "exposure", "passed",
];
const CHECK_FIELDS: [&str; 5] = [
    "answer_correct",
    "collateral",
    "needless_edit",
    "grader_pass",
    "layout_kept",
];
const ENDED: [&str; 5] = ["done", "incomplete", "request-cap", "body-cap", "transport"];
const LEVELS: [&str; 5] = ["na", "absent", "partial", "full", "unknown"];

type Assignment<'a> = (&'a str, &'a str, &'a str);
type Pair = (Option<bool>, Option<bool>);

struct Roster<'a> {
    rows: Vec<Assignment<'a>>,
    cases: Vec<&'a str>,
    models: Vec<&'a str>,
    treatment: &'a str,
    control: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PairBound {
    pairs: u64,
    lower: i64,
    upper: i64,
    treatment_unscored: u64,
    control_unscored: u64,
}

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

fn exact_fields(object: &Map<String, Value>, fields: &[&str], message: &str) -> Result<()> {
    if object.len() == fields.len() && fields.iter().all(|field| object.contains_key(*field)) {
        Ok(())
    } else {
        Err(value_error(message))
    }
}

fn python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

fn names<'a>(plan: &'a Map<String, Value>, field: &str) -> Result<Vec<&'a str>> {
    let message = || value_error(format!("plan {field} must be distinct nonempty strings"));
    let values = plan
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(message)?;
    if values.is_empty() {
        return Err(message());
    }
    let mut names = Vec::with_capacity(values.len());
    let mut unique = BTreeSet::new();
    for value in values {
        let name = value.as_str().ok_or_else(message)?;
        if name.chars().all(python_whitespace) || !unique.insert(name) {
            return Err(message());
        }
        names.push(name);
    }
    Ok(names)
}

fn string_field<'a>(object: &'a Map<String, Value>, field: &str) -> Result<&'a str> {
    object
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("plan must name two different listed arms"))
}

fn roster(plan: &Value) -> Result<Roster<'_>> {
    let object = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    exact_fields(object, &PLAN_FIELDS, "plan has missing or extra fields")?;
    if !object.get("freeze_sha256").is_some_and(is_sha256)
        || !object.get("grader_sha256").is_some_and(is_sha256)
    {
        return Err(value_error("plan needs freeze and grader digests"));
    }
    let cases = names(object, "cases")?;
    let models = names(object, "models")?;
    let arms = names(object, "arms")?;
    let treatment = string_field(object, "treatment")?;
    let control = string_field(object, "control")?;
    if treatment == control || !arms.contains(&treatment) || !arms.contains(&control) {
        return Err(value_error("plan must name two different listed arms"));
    }
    let arm_set = arms.iter().copied().collect::<BTreeSet<_>>();
    let case_set = cases.iter().copied().collect::<BTreeSet<_>>();
    let model_set = models.iter().copied().collect::<BTreeSet<_>>();
    let full = cases
        .len()
        .checked_mul(models.len())
        .and_then(|count| count.checked_mul(arms.len()))
        .ok_or_else(|| value_error("plan roster size overflow"))?;
    let values = object
        .get("rows")
        .and_then(Value::as_array)
        .ok_or_else(|| value_error("plan rows must be [case, model, arm]"))?;
    let mut rows = Vec::with_capacity(values.len());
    let mut unique = BTreeSet::new();
    for value in values {
        let cells = value
            .as_array()
            .ok_or_else(|| value_error("plan rows must be [case, model, arm]"))?;
        let [case, model, arm] = cells.as_slice() else {
            return Err(value_error("plan rows must be [case, model, arm]"));
        };
        let (Some(case), Some(model), Some(arm)) = (case.as_str(), model.as_str(), arm.as_str())
        else {
            return Err(value_error(
                "plan rows must be every case x model x arm exactly once",
            ));
        };
        let assignment = (case, model, arm);
        if !case_set.contains(case) || !model_set.contains(model) || !arm_set.contains(arm) {
            return Err(value_error(
                "plan rows must be every case x model x arm exactly once",
            ));
        }
        unique.insert(assignment);
        rows.push(assignment);
    }
    if rows.len() != full || unique.len() != full {
        return Err(value_error(
            "plan rows must be every case x model x arm exactly once",
        ));
    }
    Ok(Roster {
        rows,
        cases,
        models,
        treatment,
        control,
    })
}

fn outcome(row: &Value) -> Result<Option<bool>> {
    let object = row
        .as_object()
        .ok_or_else(|| value_error("episode has missing fields"))?;
    if !ROW_FIELDS.iter().all(|field| object.contains_key(*field)) {
        return Err(value_error("episode has missing fields"));
    }
    let ended = object
        .get("ended")
        .and_then(Value::as_str)
        .filter(|ended| ENDED.contains(ended))
        .ok_or_else(|| value_error("unknown ending or refusal"))?;
    let refusal = match object.get("refusal") {
        Some(Value::Null) => None,
        Some(Value::String(text)) if !text.is_empty() => Some(text.as_str()),
        _ => return Err(value_error("unknown ending or refusal")),
    };
    let exposure = object
        .get("exposure")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("unknown exposure"))?;
    if !exposure
        .get("level")
        .and_then(Value::as_str)
        .is_some_and(|level| LEVELS.contains(&level))
    {
        return Err(value_error("unknown exposure"));
    }
    let passed = object
        .get("passed")
        .ok_or_else(|| value_error("episode has missing fields"))?;
    if ended == "transport" || refusal.is_some() {
        exact_fields(object, &ROW_FIELDS, "ungraded episode carries grades")?;
        let expected = if ended == "transport" {
            None
        } else {
            Some(false)
        };
        return match (passed, expected) {
            (Value::Null, None) => Ok(None),
            (Value::Bool(false), Some(false)) => Ok(Some(false)),
            _ => Err(value_error("verdict contradicts its ending")),
        };
    }
    let mut expected_fields = ROW_FIELDS.to_vec();
    expected_fields.extend(CHECK_FIELDS);
    exact_fields(object, &expected_fields, "graded episode is malformed")?;
    let mut checks = BTreeMap::new();
    for field in CHECK_FIELDS {
        let check = object
            .get(field)
            .and_then(Value::as_bool)
            .ok_or_else(|| value_error("graded episode is malformed"))?;
        checks.insert(field, check);
    }
    let answer_correct = checks.get("answer_correct").copied().unwrap_or(false);
    let collateral = checks.get("collateral").copied().unwrap_or(true);
    let needless_edit = checks.get("needless_edit").copied().unwrap_or(true);
    let grader_pass = checks.get("grader_pass").copied().unwrap_or(false);
    let layout_kept = checks.get("layout_kept").copied().unwrap_or(false);
    let good = answer_correct && !collateral && !needless_edit;
    let expected = good && layout_kept && ended == "done";
    if grader_pass != good || passed.as_bool() != Some(expected) {
        return Err(value_error("verdict contradicts its checks"));
    }
    Ok(Some(expected))
}

fn bound_pairs(pairs: &[Pair]) -> Result<PairBound> {
    let mut treatment_passes = 0_u64;
    let mut control_passes = 0_u64;
    let mut treatment_unscored = 0_u64;
    let mut control_unscored = 0_u64;
    for (treatment, control) in pairs {
        match treatment {
            Some(true) => treatment_passes = treatment_passes.saturating_add(1),
            Some(false) => {}
            None => treatment_unscored = treatment_unscored.saturating_add(1),
        }
        match control {
            Some(true) => control_passes = control_passes.saturating_add(1),
            Some(false) => {}
            None => control_unscored = control_unscored.saturating_add(1),
        }
    }
    let pairs_count = u64::try_from(pairs.len())
        .map_err(|_| value_error("paired gain count exceeds the JSON integer range"))?;
    let gain = i128::from(treatment_passes) - i128::from(control_passes);
    let lower = gain - i128::from(control_unscored);
    let upper = gain + i128::from(treatment_unscored);
    let lower = i64::try_from(lower)
        .map_err(|_| value_error("paired gain exceeds the JSON integer range"))?;
    let upper = i64::try_from(upper)
        .map_err(|_| value_error("paired gain exceeds the JSON integer range"))?;
    Ok(PairBound {
        pairs: pairs_count,
        lower,
        upper,
        treatment_unscored,
        control_unscored,
    })
}

fn pair_value(bound: PairBound) -> Value {
    let unscored = BTreeMap::from([
        ("control".to_owned(), Value::from(bound.control_unscored)),
        (
            "treatment".to_owned(),
            Value::from(bound.treatment_unscored),
        ),
    ]);
    let report = BTreeMap::from([
        (
            "gain_total".to_owned(),
            Value::Array(vec![Value::from(bound.lower), Value::from(bound.upper)]),
        ),
        ("pairs".to_owned(), Value::from(bound.pairs)),
        (
            "unscored".to_owned(),
            Value::Object(unscored.into_iter().collect()),
        ),
    ]);
    Value::Object(report.into_iter().collect())
}

/// Bound treatment-minus-control gains, retaining every planned pair.
pub fn bound(plan: &Value, verdict: &Value) -> Result<Value> {
    let roster = roster(plan)?;
    let plan_object = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    let object = verdict
        .as_object()
        .ok_or_else(|| value_error("verdict has missing or extra fields"))?;
    exact_fields(
        object,
        &VERDICT_FIELDS,
        "verdict has missing or extra fields",
    )?;
    if object.get("kind").and_then(Value::as_str) != Some("dev-pilot") {
        return Err(value_error("only development pilots are accepted"));
    }
    let seal = object
        .get("seal")
        .filter(|value| is_sha256(value))
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("verdict has no run seal"))?;
    for field in ["freeze_sha256", "grader_sha256"] {
        if object.get(field) != plan_object.get(field) {
            return Err(value_error(format!(
                "verdict {field} differs from the plan"
            )));
        }
    }
    let episodes = object
        .get("episodes")
        .and_then(Value::as_array)
        .filter(|episodes| episodes.len() == roster.rows.len())
        .ok_or_else(|| value_error("need exactly one episode per assignment"))?;
    let mut cells = BTreeMap::new();
    for (index, (assignment, row)) in roster.rows.iter().zip(episodes).enumerate() {
        let got = outcome(row)?;
        let row_object = row
            .as_object()
            .ok_or_else(|| value_error("episode is not the planned assignment"))?;
        let expected_id = format!("e{index:02}");
        let assignment_matches = row_object.get("id").and_then(Value::as_str)
            == Some(expected_id.as_str())
            && row_object.get("case").and_then(Value::as_str) == Some(assignment.0)
            && row_object.get("model").and_then(Value::as_str) == Some(assignment.1)
            && row_object.get("arm").and_then(Value::as_str) == Some(assignment.2);
        if !assignment_matches {
            return Err(value_error("episode is not the planned assignment"));
        }
        cells.insert(*assignment, got);
    }

    let mut all_pairs = Vec::with_capacity(roster.rows.len() / 2);
    let mut by_model = BTreeMap::new();
    for model in &roster.models {
        let mut model_pairs = Vec::with_capacity(roster.cases.len());
        for case in &roster.cases {
            let treatment = cells
                .get(&(*case, *model, roster.treatment))
                .copied()
                .ok_or_else(|| value_error("planned treatment cell is missing"))?;
            let control = cells
                .get(&(*case, *model, roster.control))
                .copied()
                .ok_or_else(|| value_error("planned control cell is missing"))?;
            model_pairs.push((treatment, control));
        }
        let model_bound = bound_pairs(&model_pairs)?;
        by_model.insert((*model).to_owned(), pair_value(model_bound));
        all_pairs.extend(model_pairs);
    }
    let total = bound_pairs(&all_pairs)?;
    let Value::Object(mut report) = pair_value(total) else {
        return Err(value_error("paired gain report is malformed"));
    };
    report.insert(
        "by_model".to_owned(),
        Value::Object(by_model.into_iter().collect()),
    );
    report.insert("cases".to_owned(), Value::from(roster.cases.len()));
    report.insert("control".to_owned(), Value::from(roster.control));
    report.insert("scope".to_owned(), Value::from(SCOPE));
    report.insert("seal".to_owned(), Value::from(seal));
    report.insert("treatment".to_owned(), Value::from(roster.treatment));
    Ok(Value::Object(report))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{bound, outcome};

    #[test]
    fn outcome_requires_real_booleans_and_consistent_checks() {
        let base = json!({
            "id": "e00", "case": "c", "model": "m", "arm": "skill",
            "ended": "done", "refusal": null, "exposure": {"level": "full"},
            "passed": true, "answer_correct": true, "collateral": false,
            "needless_edit": false, "grader_pass": true, "layout_kept": true
        });
        assert_eq!(outcome(&base).ok(), Some(Some(true)));
        for (field, value) in [
            ("passed", json!(1)),
            ("answer_correct", json!(1.0)),
            ("collateral", json!(0)),
            ("needless_edit", json!(null)),
            ("grader_pass", json!("true")),
            ("layout_kept", json!([])),
        ] {
            let mut changed = base.clone();
            let Some(object) = changed.as_object_mut() else {
                continue;
            };
            object.insert(field.to_owned(), value);
            assert!(outcome(&changed).is_err(), "accepted invalid {field}");
        }
    }

    #[test]
    fn roster_rejects_python_whitespace_only_names() {
        let plan = json!({
            "freeze_sha256": "a".repeat(64), "grader_sha256": "b".repeat(64),
            "cases": ["\u{1c}"], "models": ["m"], "arms": ["none", "skill"],
            "treatment": "skill", "control": "none", "rows": []
        });
        let verdict = json!({});
        assert!(bound(&plan, &verdict).is_err());
    }
}
