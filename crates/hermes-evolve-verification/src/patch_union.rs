//! Screen a composed repair against its base and both standalone repairs.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};

/// One independently graded requirement inside a build arm.
///
/// Flat panels report whole-case verdicts; property panels report one named
/// requirement per case so a still-failing case cannot hide a lost property.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckId {
    /// A whole-case boolean outcome.
    Case(String),
    /// One named property of a case.
    Property(String, String),
}

impl CheckId {
    /// Render the identifier as a string or a two-element array.
    fn to_value(&self) -> Value {
        match self {
            Self::Case(case) => Value::String(case.clone()),
            Self::Property(case, property) => json!([case, property]),
        }
    }
}

#[allow(clippy::cognitive_complexity)]
fn checks(arm: &Value) -> Result<BTreeMap<CheckId, bool>> {
    let Some(object) = arm.as_object().filter(|object| !object.is_empty()) else {
        return Err(VerificationError::Value(
            "expected a nonempty case roster".to_owned(),
        ));
    };
    let nested = object.values().next().is_some_and(Value::is_object);
    let mut output = BTreeMap::new();
    for (case, result) in object {
        if case.trim().is_empty() {
            return Err(VerificationError::Value(
                "expected nonempty case IDs".to_owned(),
            ));
        }
        if !nested {
            let Some(flag) = result.as_bool() else {
                return Err(VerificationError::Value(
                    "expected boolean outcomes".to_owned(),
                ));
            };
            output.insert(CheckId::Case(case.clone()), flag);
            continue;
        }
        let Some(properties) = result.as_object().filter(|map| !map.is_empty()) else {
            return Err(VerificationError::Value(
                "expected a nonempty property map for every case".to_owned(),
            ));
        };
        for (property, passed) in properties {
            if property.trim().is_empty() {
                return Err(VerificationError::Value(
                    "expected nonempty property IDs and boolean outcomes".to_owned(),
                ));
            }
            let Some(flag) = passed.as_bool() else {
                return Err(VerificationError::Value(
                    "expected nonempty property IDs and boolean outcomes".to_owned(),
                ));
            };
            output.insert(CheckId::Property(case.clone(), property.clone()), flag);
        }
    }
    Ok(output)
}

fn passes(arms: &Map<String, Value>) -> Result<BTreeMap<String, BTreeSet<CheckId>>> {
    let mut roster: Option<BTreeSet<CheckId>> = None;
    let mut passed = BTreeMap::new();
    for (name, arm) in arms {
        let checks = checks(arm)?;
        let keys: BTreeSet<CheckId> = checks.keys().cloned().collect();
        if let Some(expected) = roster.as_ref() {
            if expected != &keys {
                return Err(VerificationError::Value(
                    "expected the same checks in every arm".to_owned(),
                ));
            }
        } else {
            roster = Some(keys);
        }
        passed.insert(
            name.clone(),
            checks
                .into_iter()
                .filter(|(_, flag)| *flag)
                .map(|(key, _)| key)
                .collect(),
        );
    }
    Ok(passed)
}

fn improves<T: Ord>(joint: &BTreeSet<T>, comparators: impl Iterator<Item = BTreeSet<T>>) -> bool {
    for checks in comparators {
        if !checks.is_subset(joint) || checks.len() >= joint.len() {
            return false;
        }
    }
    true
}

/// Collect the fully passing cases of every arm.
///
/// Only call this after `passes` validated every value and the shared roster:
/// a case is complete when every listed property passes, or when the flat
/// whole-case boolean is true.
fn complete_cases(arms: &Map<String, Value>) -> Result<BTreeMap<String, BTreeSet<String>>> {
    let mut complete = BTreeMap::new();
    for (name, arm) in arms {
        let checks = checks(arm)?;
        let mut finished: BTreeMap<String, bool> = BTreeMap::new();
        for (check, passed) in &checks {
            let case = match check {
                CheckId::Case(case) | CheckId::Property(case, _) => case,
            };
            let state = finished.entry(case.clone()).or_insert(true);
            *state = *state && *passed;
        }
        let done: BTreeSet<String> = finished
            .into_iter()
            .filter(|(_, passed)| *passed)
            .map(|(case, _)| case)
            .collect();
        complete.insert(name.clone(), done);
    }
    Ok(complete)
}

/// Screen a joint repair against its base and both parents.
///
/// Every arm must contain the same nonempty set of checks. A property panel
/// reports losses as `[case, property]` pairs so delimiters in identifiers are
/// unambiguous. With `require_complete_gain` the joint arm must additionally
/// finish at least one more whole case than every comparator, and the newly
/// completed case IDs per comparator are reported in `completed_over`.
pub fn screen(
    base: &Value,
    left: &Value,
    right: &Value,
    joint: &Value,
    require_complete_gain: bool,
) -> Result<Value> {
    let mut arms = Map::new();
    arms.insert("base".to_owned(), base.clone());
    arms.insert("left".to_owned(), left.clone());
    arms.insert("right".to_owned(), right.clone());
    arms.insert("joint".to_owned(), joint.clone());
    let mut passed = passes(&arms)?;
    let Some(combined) = passed.remove("joint") else {
        return Err(VerificationError::Value(
            "expected the same checks in every arm".to_owned(),
        ));
    };
    let mut previous: BTreeSet<CheckId> = BTreeSet::new();
    for checks in passed.values() {
        previous.extend(checks.iter().cloned());
    }
    let lost: Vec<Value> = previous
        .difference(&combined)
        .map(CheckId::to_value)
        .collect();
    let joint_only: Vec<Value> = combined
        .difference(&previous)
        .map(CheckId::to_value)
        .collect();
    let mut lost_from = Map::new();
    let mut gained_over = Map::new();
    for (name, checks) in &passed {
        let lost_ids: Vec<Value> = checks
            .difference(&combined)
            .map(CheckId::to_value)
            .collect();
        let gained_ids: Vec<Value> = combined.difference(checks).map(CheckId::to_value).collect();
        lost_from.insert(name.clone(), Value::Array(lost_ids));
        gained_over.insert(name.clone(), Value::Array(gained_ids));
    }
    // Complementary fixes can beat both parents without a joint-only pass.
    let mut hold = !improves(&combined, passed.values().cloned());
    let mut result = Map::new();
    if require_complete_gain {
        let mut complete = complete_cases(&arms)?;
        let Some(done) = complete.remove("joint") else {
            return Err(VerificationError::Value(
                "expected the same checks in every arm".to_owned(),
            ));
        };
        let mut completed_over = Map::new();
        for (name, old) in &complete {
            let gained: Vec<Value> = done.difference(old).cloned().map(Value::String).collect();
            completed_over.insert(name.clone(), Value::Array(gained));
        }
        hold |= !improves(&done, complete.values().cloned());
        result.insert("completed_over".to_owned(), Value::Object(completed_over));
    }
    result.insert("lost".to_owned(), Value::Array(lost));
    result.insert("joint_only".to_owned(), Value::Array(joint_only));
    result.insert("lost_from".to_owned(), Value::Object(lost_from));
    result.insert("gained_over".to_owned(), Value::Object(gained_over));
    result.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(result))
}

/// Screen a panel object with `base`, `left`, `right`, and `joint` arms.
pub fn screen_panel(panel: &Value, require_complete_gain: bool) -> Result<Value> {
    let Some(object) = panel.as_object() else {
        return Err(VerificationError::Value(
            "expected a panel object".to_owned(),
        ));
    };
    let missing = || VerificationError::Value("missing panel field".to_owned());
    let base = object.get("base").ok_or_else(missing)?;
    let left = object.get("left").ok_or_else(missing)?;
    let right = object.get("right").ok_or_else(missing)?;
    let joint = object.get("joint").ok_or_else(missing)?;
    screen(base, left, right, joint, require_complete_gain)
}

/// Derive proposal grades from shared check sets.
///
/// A joint verdict is reused only inside the comparison it was produced for.
/// Plans naming build IDs that are absent from the supplied build map are
/// skipped rather than credited. With `require_complete_gain` a proposal must
/// also strictly grow the set of fully passing cases over every comparator.
#[allow(clippy::cognitive_complexity)]
pub fn grades(plan: &Value, builds: &Value, require_complete_gain: bool) -> Result<Value> {
    let message = "expected a nonempty comparison map and a build map";
    let Some(plan_object) = plan.as_object().filter(|object| !object.is_empty()) else {
        return Err(VerificationError::Value(message.to_owned()));
    };
    let Some(build_map) = builds.as_object() else {
        return Err(VerificationError::Value(message.to_owned()));
    };
    let mut parsed: Vec<(String, Vec<String>)> = Vec::with_capacity(plan_object.len());
    let mut planned = BTreeSet::new();
    for (key, ids_value) in plan_object {
        let Some(ids) = ids_value.as_array() else {
            return Err(VerificationError::Value(
                "expected proposal ID and four build IDs in base, left, right, joint order"
                    .to_owned(),
            ));
        };
        if key.trim().is_empty() || ids.len() != 4 {
            return Err(VerificationError::Value(
                "expected proposal ID and four build IDs in base, left, right, joint order"
                    .to_owned(),
            ));
        }
        let mut names = Vec::with_capacity(4);
        for id in ids {
            let Some(name) = id.as_str().filter(|name| !name.trim().is_empty()) else {
                return Err(VerificationError::Value(
                    "expected proposal ID and four build IDs in base, left, right, joint order"
                        .to_owned(),
                ));
            };
            names.push(name.to_owned());
        }
        planned.extend(names.iter().cloned());
        parsed.push((key.clone(), names));
    }
    if build_map.keys().any(|key| !planned.contains(key)) {
        return Err(VerificationError::Value("unplanned build".to_owned()));
    }
    let passing_map = passes(build_map)?;
    let complete_map = if require_complete_gain {
        Some(complete_cases(build_map)?)
    } else {
        None
    };
    let mut results = Map::new();
    for (key, ids) in parsed {
        if !ids.iter().all(|id| passing_map.contains_key(id)) {
            continue;
        }
        let Some(joint) = passing_map.get(&ids[3]) else {
            continue;
        };
        let comparators = ids
            .iter()
            .take(3)
            .filter_map(|id| passing_map.get(id).cloned());
        let mut graded = improves(joint, comparators);
        if let Some(complete) = complete_map.as_ref() {
            let Some(done) = complete.get(&ids[3]) else {
                continue;
            };
            let done_comparators = ids
                .iter()
                .take(3)
                .filter_map(|id| complete.get(id).cloned());
            graded &= improves(done, done_comparators);
        }
        results.insert(key, Value::Bool(graded));
    }
    Ok(Value::Object(results))
}
