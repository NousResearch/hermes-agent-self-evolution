//! Check three-arm execution orders under pair-specific carryover.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::error::{Result, VerificationError};
use crate::json::strict_u64;

type Order<'a> = [&'a str; 3];
type Cases<'a> = BTreeMap<&'a str, Order<'a>>;

fn python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

fn nonempty(value: &Value) -> Option<&str> {
    value
        .as_str()
        .filter(|text| !text.chars().all(python_whitespace))
}

fn read_row(value: &Value) -> Result<(&str, &str, &str)> {
    let error = || VerificationError::Value("each row needs three nonempty strings".to_owned());
    let Some(values) = value.as_array() else {
        return Err(error());
    };
    let [case, route, arm] = values.as_slice() else {
        return Err(error());
    };
    let (Some(case), Some(route), Some(arm)) = (nonempty(case), nonempty(route), nonempty(arm))
    else {
        return Err(error());
    };
    Ok((case, route, arm))
}

fn route_distance(cases: &Cases<'_>, arms: Order<'_>) -> u64 {
    let mut counts = BTreeMap::new();
    for order in cases.values() {
        *counts.entry(*order).or_insert(0_u64) += 1;
    }
    let [a, b, c] = arms;
    let mut distance = 0_u64;
    for orientation in [[a, b, c], [a, c, b]] {
        let [first, second, third] = orientation;
        let rotations = [
            [first, second, third],
            [second, third, first],
            [third, first, second],
        ];
        let minimum = rotations
            .into_iter()
            .map(|rotation| counts.get(&rotation).copied().unwrap_or(0))
            .min()
            .unwrap_or(0);
        distance += minimum;
    }
    distance
}

/// Audit consecutive three-row blocks and report per-route deletion distances.
pub fn audit(panel: &Value) -> Result<Value> {
    let Some(object) = panel.as_object() else {
        return Err(VerificationError::Value(
            "expected rows and losses".to_owned(),
        ));
    };
    if object.len() != 2 || !object.contains_key("rows") || !object.contains_key("losses") {
        return Err(VerificationError::Value(
            "expected rows and losses".to_owned(),
        ));
    }
    let losses = object.get("losses").and_then(strict_u64).ok_or_else(|| {
        VerificationError::Value("losses must be a nonnegative number of whole cases".to_owned())
    })?;
    let rows = object
        .get("rows")
        .and_then(Value::as_array)
        .filter(|rows| !rows.is_empty() && rows.len().is_multiple_of(3))
        .ok_or_else(|| {
            VerificationError::Value(
                "expected consecutive triples of [case, route, arm]".to_owned(),
            )
        })?;

    let mut arm_set: Option<Order<'_>> = None;
    let mut routes: BTreeMap<&str, Cases<'_>> = BTreeMap::new();
    for block in rows.as_chunks::<3>().0 {
        let observations = block.iter().map(read_row).collect::<Result<Vec<_>>>()?;
        let [first, second, third] = observations.as_slice() else {
            return Err(VerificationError::Value(
                "each row needs three nonempty strings".to_owned(),
            ));
        };
        let case = first.0;
        let route = first.1;
        let order = [first.2, second.2, third.2];
        if observations
            .iter()
            .any(|(other_case, other_route, _)| *other_case != case || *other_route != route)
        {
            return Err(VerificationError::Value(
                "each block needs the same three distinct arms on one case and route".to_owned(),
            ));
        }
        let mut sorted = order;
        sorted.sort_unstable();
        if sorted.iter().collect::<BTreeSet<_>>().len() != 3 {
            return Err(VerificationError::Value(
                "each block needs the same three distinct arms on one case and route".to_owned(),
            ));
        }
        match arm_set {
            Some(expected) if sorted != expected => {
                return Err(VerificationError::Value(
                    "each block needs the same three distinct arms on one case and route"
                        .to_owned(),
                ));
            }
            Some(_) => {}
            None => arm_set = Some(sorted),
        }
        let cases = routes.entry(route).or_default();
        if cases.insert(case, order).is_some() {
            return Err(VerificationError::Value(
                "repeated case on route".to_owned(),
            ));
        }
    }

    let Some(arms) = arm_set else {
        return Err(VerificationError::Value(
            "expected consecutive triples of [case, route, arm]".to_owned(),
        ));
    };
    let Some(expected_cases) = routes.values().next() else {
        return Err(VerificationError::Value(
            "expected consecutive triples of [case, route, arm]".to_owned(),
        ));
    };
    if routes
        .values()
        .any(|cases| !cases.keys().eq(expected_cases.keys()))
    {
        return Err(VerificationError::Value(
            "routes must cover the same cases".to_owned(),
        ));
    }

    let mut weakest: Option<u64> = None;
    let mut route_reports = BTreeMap::new();
    for (route, cases) in &routes {
        let distance = route_distance(cases, arms);
        weakest = Some(weakest.map_or(distance, |current| current.min(distance)));
        let route_report = BTreeMap::from([
            ("blocks".to_owned(), json!(cases.len())),
            ("distance".to_owned(), json!(distance)),
        ]);
        route_reports.insert(
            (*route).to_owned(),
            Value::Object(route_report.into_iter().collect()),
        );
    }
    let Some(weakest) = weakest else {
        return Err(VerificationError::Value(
            "expected consecutive triples of [case, route, arm]".to_owned(),
        ));
    };
    let report = BTreeMap::from([
        ("identified".to_owned(), Value::Bool(weakest > 0)),
        ("losses".to_owned(), json!(losses)),
        ("robust".to_owned(), Value::Bool(weakest > losses)),
        (
            "routes".to_owned(),
            Value::Object(route_reports.into_iter().collect()),
        ),
    ]);
    Ok(Value::Object(report.into_iter().collect()))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::audit;

    type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
    type TestResult = AnyResult<()>;

    const ABC: [&str; 3] = ["A", "B", "C"];
    const ACB: [&str; 3] = ["A", "C", "B"];
    const BAC: [&str; 3] = ["B", "A", "C"];
    const BCA: [&str; 3] = ["B", "C", "A"];
    const CAB: [&str; 3] = ["C", "A", "B"];
    const CBA: [&str; 3] = ["C", "B", "A"];
    const PERMUTATIONS: [[&str; 3]; 6] = [ABC, ACB, BAC, BCA, CAB, CBA];

    fn panel_on(route: &str, orders: &[[&str; 3]]) -> Value {
        let mut rows = Vec::new();
        for (index, order) in orders.iter().enumerate() {
            for arm in order {
                rows.push(json!([index.to_string(), route, arm]));
            }
        }
        json!({"rows": rows, "losses": 1})
    }

    fn panel(orders: &[[&str; 3]]) -> Value {
        panel_on("route", orders)
    }

    fn rows(panel: &Value) -> AnyResult<Vec<Value>> {
        panel
            .get("rows")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| "missing rows".into())
    }

    fn with_losses(panel: &Value, losses: &Value) -> AnyResult<Value> {
        Ok(json!({"rows": rows(panel)?, "losses": losses}))
    }

    fn multi_route_panel() -> AnyResult<Value> {
        let mut combined = rows(&panel(&PERMUTATIONS))?;
        combined.extend(rows(&panel_on("other", &[ABC; 6]))?);
        Ok(json!({"rows": combined, "losses": 1}))
    }

    fn flag(report: &Value, key: &str) -> bool {
        report.get(key).and_then(Value::as_bool) == Some(true)
    }

    #[test]
    fn census_and_weakest_route_match_reference() -> TestResult {
        let complete = audit(&panel(&PERMUTATIONS))?;
        assert_eq!(
            complete,
            json!({
                "identified": true,
                "losses": 1,
                "robust": true,
                "routes": {"route": {"blocks": 6, "distance": 2}}
            })
        );

        let mut designs: Vec<Vec<[&str; 3]>> = vec![Vec::new()];
        for _ in 0..4 {
            let mut expanded = Vec::with_capacity(designs.len() * PERMUTATIONS.len());
            for design in &designs {
                for order in PERMUTATIONS {
                    let mut next = design.clone();
                    next.push(order);
                    expanded.push(next);
                }
            }
            designs = expanded;
        }
        assert_eq!(designs.len(), 6_usize.pow(4));
        let mut identified = 0_usize;
        for design in &designs {
            identified += usize::from(flag(&audit(&panel(design))?, "identified"));
        }
        assert_eq!(identified, 216);

        let imbalanced = audit(&multi_route_panel()?)?;
        assert!(!flag(&imbalanced, "identified"));
        assert!(!flag(&imbalanced, "robust"));
        Ok(())
    }

    #[test]
    fn panel_schema_and_losses_are_strict() -> TestResult {
        let valid_rows = rows(&panel(&[ABC]))?;
        for invalid in [
            Value::Null,
            json!([]),
            json!({}),
            json!({"rows": valid_rows.clone()}),
            json!({"losses": 1}),
            json!({"rows": valid_rows.clone(), "losses": 1, "extra": true}),
            json!({"rows": {}, "losses": 1}),
            panel(&[]),
        ] {
            assert!(
                audit(&invalid).is_err(),
                "accepted invalid panel: {invalid}"
            );
        }
        for losses in [
            json!(true),
            json!(false),
            json!(-1),
            json!(1.0),
            json!("1"),
            Value::Null,
        ] {
            assert!(audit(&with_losses(&panel(&[ABC]), &losses)?).is_err());
        }

        assert!(audit(&with_losses(&panel(&PERMUTATIONS), &json!(0))?).is_ok());
        let maximum = audit(&with_losses(&panel(&PERMUTATIONS), &json!(u64::MAX))?)?;
        assert_eq!(
            maximum.get("losses").and_then(Value::as_u64),
            Some(u64::MAX)
        );
        assert!(!flag(&maximum, "robust"));
        Ok(())
    }

    #[test]
    fn python_whitespace_only_case_route_and_arm_are_rejected() {
        for (field, row) in [
            ("case", json!(["\u{1c}", "route", "A"])),
            ("route", json!(["case", "\u{1c}", "A"])),
            ("arm", json!(["case", "route", "\u{1c}"])),
        ] {
            assert!(super::read_row(&row).is_err(), "accepted U+001C as {field}");
        }
    }

    #[test]
    fn malformed_blocks_and_route_scopes_are_rejected() -> TestResult {
        let mut incomplete = rows(&panel(&[ABC]))?;
        incomplete.push(json!(["1", "route", "A"]));
        incomplete.push(json!(["1", "route", "B"]));
        let mut repeated = rows(&panel(&[ABC]))?;
        repeated.extend(repeated.clone());
        let mut mismatched = rows(&multi_route_panel()?)?;
        mismatched.truncate(mismatched.len().saturating_sub(3));

        let mut invalid = vec![
            json!({"rows": incomplete, "losses": 1}),
            json!({"rows": repeated, "losses": 1}),
            json!({"rows": mismatched, "losses": 1}),
            panel(&[ABC, ["B", "C", "D"]]),
            panel(&[["A", "A", "B"]]),
            json!({"rows": [
                ["0", "route", "A"],
                ["1", "route", "B"],
                ["0", "route", "C"]
            ], "losses": 1}),
            json!({"rows": [
                ["0", "route", "A"],
                ["0", "other", "B"],
                ["0", "route", "C"]
            ], "losses": 1}),
        ];
        for row in [
            json!(["0", "route"]),
            json!(["0", "route", "A", "extra"]),
            json!(["0", "route", 1]),
            json!(["0", "route", " "]),
            json!(["", "route", "A"]),
            json!(["0", " \t", "A"]),
            json!("not-a-row"),
        ] {
            invalid.push(json!({"rows": [
                row,
                ["0", "route", "B"],
                ["0", "route", "C"]
            ], "losses": 1}));
        }
        for candidate in invalid {
            assert!(
                audit(&candidate).is_err(),
                "accepted invalid ordering: {candidate}"
            );
        }
        Ok(())
    }
}
