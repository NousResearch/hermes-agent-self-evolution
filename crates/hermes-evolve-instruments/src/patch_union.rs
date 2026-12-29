//! Screen a composed repair against its base and both standalone repairs.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{as_object, has_content, invalid};

/// Validate arm rosters and return passed-case sets per build arm.
fn passes(arms: &Map<String, Value>) -> Result<BTreeMap<String, BTreeSet<String>>> {
    if arms.is_empty() {
        return Ok(BTreeMap::new());
    }
    let Some(base_value) = arms.values().next() else {
        return Ok(BTreeMap::new());
    };
    let Some(base) = base_value.as_object() else {
        return invalid("expected the same nonempty case roster in every arm");
    };
    if base.is_empty() {
        return invalid("expected the same nonempty case roster in every arm");
    }
    let mut passed = BTreeMap::new();
    for (name, arm_value) in arms {
        let roster_message = "expected the same nonempty case roster in every arm";
        let Some(arm) = arm_value.as_object() else {
            return invalid(roster_message);
        };
        if arm.is_empty()
            || arm.len() != base.len()
            || !base.keys().all(|key| arm.contains_key(key))
        {
            return invalid(roster_message);
        }
        let mut checks = BTreeSet::new();
        for (case, outcome) in arm {
            if !has_content(case) {
                return invalid("expected nonempty case IDs and boolean outcomes");
            }
            let Some(flag) = outcome.as_bool() else {
                return invalid("expected nonempty case IDs and boolean outcomes");
            };
            if flag {
                checks.insert(case.clone());
            }
        }
        passed.insert(name.clone(), checks);
    }
    Ok(passed)
}

/// Return true when every comparator is a proper subset of the joint set.
fn improves(joint: &BTreeSet<String>, comparators: impl Iterator<Item = BTreeSet<String>>) -> bool {
    for checks in comparators {
        if !checks.is_subset(joint) || checks.len() >= joint.len() {
            return false;
        }
    }
    true
}

/// Derive proposal grades from shared build check sets.
pub fn grades(plan: &Value, builds: &Value) -> Result<Value> {
    let Some(plan_object) = plan.as_object() else {
        return invalid("expected a nonempty comparison map and a build map");
    };
    let Some(build_map) = builds.as_object() else {
        return invalid("expected a nonempty comparison map and a build map");
    };
    if plan_object.is_empty() {
        return invalid("expected a nonempty comparison map and a build map");
    }
    let mut planned_ids = BTreeSet::new();
    let mut parsed_plan: Vec<(&String, Vec<String>)> = Vec::with_capacity(plan_object.len());
    for (key, ids_value) in plan_object {
        let message = "expected proposal ID and four build IDs in base, left, right, joint order";
        let Some(ids) = ids_value.as_array() else {
            return invalid(message);
        };
        if ids.len() != 4 || !has_content(key) {
            return invalid(message);
        }
        let mut names = Vec::with_capacity(4);
        for id in ids {
            let Some(name) = id.as_str() else {
                return invalid(message);
            };
            if !has_content(name) {
                return invalid(message);
            }
            names.push(name.to_owned());
        }
        planned_ids.extend(names.iter().cloned());
        parsed_plan.push((key, names));
    }
    if build_map.keys().any(|key| !planned_ids.contains(key)) {
        return invalid("unplanned build");
    }
    let passed = passes(build_map)?;
    let mut results = Map::new();
    for (key, ids) in parsed_plan {
        let Some(joint) = ids.get(3).and_then(|id| passed.get(id)) else {
            continue;
        };
        let comparators: Vec<BTreeSet<String>> = ids
            .iter()
            .take(3)
            .filter_map(|id| passed.get(id))
            .cloned()
            .collect();
        if comparators.len() != 3 {
            continue;
        }
        results.insert(
            key.clone(),
            Value::Bool(improves(joint, comparators.into_iter())),
        );
    }
    Ok(Value::Object(results))
}

/// Screen a joint repair against its base and both parents.
pub fn screen(base: &Value, left: &Value, right: &Value, joint: &Value) -> Result<Value> {
    let mut arms = Map::new();
    arms.insert("base".to_owned(), base.clone());
    arms.insert("left".to_owned(), left.clone());
    arms.insert("right".to_owned(), right.clone());
    arms.insert("joint".to_owned(), joint.clone());
    let mut passed = passes(&arms)?;
    let Some(combined) = passed.remove("joint") else {
        return invalid("expected the same nonempty case roster in every arm");
    };
    let mut previous: BTreeSet<String> = BTreeSet::new();
    for checks in passed.values() {
        previous.extend(checks.iter().cloned());
    }
    let lost: Vec<Value> = previous
        .difference(&combined)
        .cloned()
        .map(Value::String)
        .collect();
    let joint_only: Vec<Value> = combined
        .difference(&previous)
        .cloned()
        .map(Value::String)
        .collect();
    let mut lost_from = Map::new();
    let mut gained_over = Map::new();
    for (name, checks) in &passed {
        let lost_ids: Vec<Value> = checks
            .difference(&combined)
            .cloned()
            .map(Value::String)
            .collect();
        lost_from.insert(name.clone(), Value::Array(lost_ids));
        let gained_ids: Vec<Value> = combined
            .difference(checks)
            .cloned()
            .map(Value::String)
            .collect();
        gained_over.insert(name.clone(), Value::Array(gained_ids));
    }
    let hold = !improves(&combined, passed.values().cloned());
    let mut result = Map::new();
    result.insert("lost".to_owned(), Value::Array(lost));
    result.insert("joint_only".to_owned(), Value::Array(joint_only));
    result.insert("lost_from".to_owned(), Value::Object(lost_from));
    result.insert("gained_over".to_owned(), Value::Object(gained_over));
    result.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(result))
}

/// Screen a panel object using the reference keyword names.
pub fn screen_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let base = object
        .get("base")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let left = object
        .get("left")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let right = object
        .get("right")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let joint = object
        .get("joint")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    screen(base, left, right, joint)
}
