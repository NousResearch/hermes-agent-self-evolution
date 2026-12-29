//! Screen control-side reach without selecting on treatment or deleting bypass costs.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{as_array, exact_u64, has_content, invalid, is_clean, json_int};

/// Maximum number of rows accepted in any route, case or pair roster.
pub const MAX_PANEL_ITEMS: usize = 5_000;

/// Parsed per-route case outcome pair.
#[derive(Clone)]
struct PairArms {
    /// Control arm observation list.
    control: Value,
    /// Candidate arm observation list.
    candidate: Value,
}

/// One planned route with its completed case pairs.
struct RouteRun {
    /// Provider label.
    provider: String,
    /// Model label.
    model: String,
    /// Case key to paired arms.
    pairs: BTreeMap<String, PairArms>,
}

/// One planned case descriptor.
struct CaseSpec {
    /// Case key.
    key: String,
    /// Independent family label.
    family: String,
    /// Action space (`forced` or `choice`).
    mode: String,
}

/// Parsed arm flags and metered cost.
struct Arm {
    /// Visible, dispatched, compliant and verified flags.
    flags: [bool; 4],
    /// Metered nanodollars.
    cost: i128,
}

/// Validate a roster array and return rows with exact width and clean labels.
fn roster_rows(rows: &Value, width: usize, labels: usize) -> Result<Vec<&[Value]>> {
    let message = "expected nonempty roster";
    let list = as_array(rows, message)?;
    if list.is_empty() {
        return invalid(message);
    }
    if list.len() > MAX_PANEL_ITEMS {
        return invalid("expected roster within panel item limit");
    }
    let mut parsed = Vec::with_capacity(list.len());
    for row in list {
        let Some(items) = row.as_array() else {
            return invalid("unexpected row shape or label");
        };
        if items.len() != width {
            return invalid("unexpected row shape or label");
        }
        for item in items.iter().take(labels) {
            let Some(text) = item.as_str() else {
                return invalid("unexpected row shape or label");
            };
            if !has_content(text) || !is_clean(text) {
                return invalid("unexpected row shape or label");
            }
        }
        parsed.push(items.as_slice());
    }
    Ok(parsed)
}

/// Validate one arm observation list.
fn parse_arm(value: &Value) -> Result<Arm> {
    let message = "expected visible, dispatched, compliant, verified and metered nanodollars";
    let Some(items) = value.as_array() else {
        return invalid(message);
    };
    if items.len() != 5 {
        return invalid(message);
    }
    let mut flags = [false; 4];
    for (index, flag) in flags.iter_mut().enumerate() {
        let Some(value) = items.get(index).and_then(Value::as_bool) else {
            return invalid(message);
        };
        *flag = value;
    }
    let cost = exact_u64(items.get(4).unwrap_or(&Value::Null), message)?;
    Ok(Arm {
        flags,
        cost: i128::from(cost),
    })
}

/// Build one route report from complete case pairs.
fn route_report(route: &RouteRun, roster: &[CaseSpec], min_families: u64) -> Result<Value> {
    let mut families: BTreeSet<String> = BTreeSet::new();
    let mut choice = [0_i128, 0_i128];
    let mut forced = [0_i128, 0_i128];
    let mut invisible = [0_i128, 0_i128];
    let mut bypass = [0_i128, 0_i128];
    let mut violations = [0_i128, 0_i128];
    let mut both = 0_i128;
    let mut control_only = 0_i128;
    let mut candidate_only = 0_i128;
    let mut neither = 0_i128;
    let mut lost = 0_i128;
    let mut gained = 0_i128;
    for case in roster {
        let pair = route.pairs.get(&case.key).ok_or_else(|| {
            crate::error::InstrumentsError::Value("incomplete route by case roster".to_owned())
        })?;
        let control = parse_arm(&pair.control)?;
        let candidate = parse_arm(&pair.candidate)?;
        let costs = if case.mode == "choice" {
            &mut choice
        } else {
            &mut forced
        };
        costs[0] = costs[0]
            .checked_add(control.cost)
            .ok_or_else(|| crate::error::InstrumentsError::Value("integer overflow".to_owned()))?;
        costs[1] = costs[1]
            .checked_add(candidate.cost)
            .ok_or_else(|| crate::error::InstrumentsError::Value("integer overflow".to_owned()))?;
        if case.mode == "forced" {
            continue;
        }
        for (index, arm) in [&control, &candidate].into_iter().enumerate() {
            let visible = arm.flags.first().copied().unwrap_or(false);
            let dispatched = arm.flags.get(1).copied().unwrap_or(false);
            let compliant = arm.flags.get(2).copied().unwrap_or(false);
            invisible[index] += i128::from(!visible);
            bypass[index] += i128::from(visible && !dispatched);
            violations[index] += i128::from(!compliant);
        }
        let a = control.flags[0] && control.flags[1] && control.flags[2];
        let old = control.flags[2] && control.flags[3];
        let b = candidate.flags[0] && candidate.flags[1] && candidate.flags[2];
        let new = candidate.flags[2] && candidate.flags[3];
        if a {
            families.insert(case.family.clone());
        }
        both += i128::from(a && b);
        control_only += i128::from(a && !b);
        candidate_only += i128::from(b && !a);
        neither += i128::from(!a && !b);
        lost += i128::from(old && !new);
        gained += i128::from(new && !old);
    }
    let family_count = u64::try_from(families.len()).unwrap_or(u64::MAX);
    let hold = family_count < min_families || lost > 0;
    let array_value = |values: [i128; 2]| -> Result<Value> {
        Ok(Value::Array(vec![
            json_int(values[0])?,
            json_int(values[1])?,
        ]))
    };
    let mut report = Map::new();
    report.insert("provider".to_owned(), Value::String(route.provider.clone()));
    report.insert("model".to_owned(), Value::String(route.model.clone()));
    report.insert(
        "control_families".to_owned(),
        json_int(i128::try_from(families.len()).unwrap_or(i128::MAX))?,
    );
    report.insert("both".to_owned(), json_int(both)?);
    report.insert("control_only".to_owned(), json_int(control_only)?);
    report.insert("candidate_only".to_owned(), json_int(candidate_only)?);
    report.insert("neither".to_owned(), json_int(neither)?);
    report.insert("invisible".to_owned(), array_value(invisible)?);
    report.insert("bypass".to_owned(), array_value(bypass)?);
    report.insert("violations".to_owned(), array_value(violations)?);
    report.insert("lost".to_owned(), json_int(lost)?);
    report.insert("gained".to_owned(), json_int(gained)?);
    report.insert("choice_cost_nusd".to_owned(), array_value(choice)?);
    report.insert("forced_cost_nusd".to_owned(), array_value(forced)?);
    report.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(report))
}

/// Audit autonomous control exposure per route on paired case panels.
pub fn screen(routes: &Value, cases: &Value, pairs: &Value, min_families: &Value) -> Result<Value> {
    let floor_message = "expected a positive independent family floor";
    let floor = exact_u64(min_families, floor_message)?;
    if floor < 1 {
        return invalid(floor_message);
    }
    let route_rows = roster_rows(routes, 2, 2)?;
    let mut route_positions: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut route_runs = Vec::with_capacity(route_rows.len());
    for row in &route_rows {
        let provider = row[0].as_str().unwrap_or("").to_owned();
        let model = row[1].as_str().unwrap_or("").to_owned();
        let key = (provider.clone(), model.clone());
        if route_positions.contains_key(&key) {
            return invalid("duplicate route or case");
        }
        route_positions.insert(key, route_runs.len());
        route_runs.push(RouteRun {
            provider,
            model,
            pairs: BTreeMap::new(),
        });
    }
    let case_rows = roster_rows(cases, 3, 3)?;
    let mut seen_cases = BTreeSet::new();
    let mut roster: Vec<CaseSpec> = Vec::with_capacity(case_rows.len());
    for row in &case_rows {
        let key = row[0].as_str().unwrap_or("").to_owned();
        if !seen_cases.insert(key.clone()) {
            return invalid("duplicate route or case");
        }
        roster.push(CaseSpec {
            key,
            family: row[1].as_str().unwrap_or("").to_owned(),
            mode: row[2].as_str().unwrap_or("").to_owned(),
        });
    }
    if roster
        .iter()
        .any(|case| case.mode != "forced" && case.mode != "choice")
    {
        return invalid("unknown action space");
    }
    let pair_rows = roster_rows(pairs, 5, 3)?;
    for row in pair_rows {
        let case_key = row[0].as_str().unwrap_or("").to_owned();
        let provider = row[1].as_str().unwrap_or("").to_owned();
        let model = row[2].as_str().unwrap_or("").to_owned();
        let route_key = (provider, model);
        let Some(&position) = route_positions.get(&route_key) else {
            return invalid("unplanned or duplicate pair");
        };
        let Some(route) = route_runs.get_mut(position) else {
            return invalid("unplanned or duplicate pair");
        };
        if !seen_cases.contains(&case_key) || route.pairs.contains_key(&case_key) {
            return invalid("unplanned or duplicate pair");
        }
        route.pairs.insert(
            case_key,
            PairArms {
                control: row[3].clone(),
                candidate: row[4].clone(),
            },
        );
    }
    if route_runs
        .iter()
        .any(|route| route.pairs.len() != roster.len())
    {
        return invalid("incomplete route by case roster");
    }
    let mut reports = Vec::with_capacity(route_runs.len());
    let mut any_hold = false;
    for route in &route_runs {
        let report = route_report(route, &roster, floor)?;
        if report.get("hold").and_then(Value::as_bool) == Some(true) {
            any_hold = true;
        }
        reports.push(report);
    }
    let mut result = Map::new();
    result.insert("hold".to_owned(), Value::Bool(any_hold));
    result.insert("routes".to_owned(), Value::Array(reports));
    Ok(Value::Object(result))
}

/// Audit a panel object using the reference keyword names.
pub fn screen_panel(panel: &Value) -> Result<Value> {
    let Some(object) = panel.as_object() else {
        return invalid("expected panel object");
    };
    let missing = "missing panel field";
    let routes = object
        .get("routes")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let cases = object
        .get("cases")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let pairs = object
        .get("pairs")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let min_families = object
        .get("min_families")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    screen(routes, cases, pairs, min_families)
}
