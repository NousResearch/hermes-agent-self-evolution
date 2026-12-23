//! Deterministic contracts for selector-transcript hindsight ceilings.

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_verification::transcript_ceiling::{
    evaluate, evaluate_with_state_limit, partition,
};
use serde_json::{Map, Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
type Row = (Value, String, &'static str);

fn panel(rows: &[Row]) -> (Value, Value) {
    let mut views = Map::new();
    let mut labels = Map::new();
    for (index, (visible, group, label)) in rows.iter().enumerate() {
        let case = format!("c{index}");
        views.insert(
            case.clone(),
            json!({"request": {"q": 1}, "outcomes": visible}),
        );
        labels.insert(case, json!({"group": group, "label": label}));
    }
    (Value::Object(views), Value::Object(labels))
}

fn score(rows: &[Row], neutral: bool, target: Option<u64>) -> TestResult<Value> {
    let (views, labels) = panel(rows);
    Ok(evaluate(&views, &labels, neutral, target, true)?)
}

fn next_value(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 32
}

fn generated_rows_varied(seed: u64) -> Vec<Row> {
    let labels = ["gain", "gain", "harm", "neutral"];
    let mut state = seed;
    let inputs = 1 + (next_value(&mut state) % 8);
    let groups = 1 + (next_value(&mut state) % 6);
    let count = 1 + usize::try_from(next_value(&mut state) % 26).unwrap_or_default();
    (0..count)
        .map(|_| {
            let visible = json!(next_value(&mut state) % inputs);
            let group = format!("g{}", next_value(&mut state) % groups);
            let label_idx =
                usize::try_from(next_value(&mut state) % (labels.len() as u64)).unwrap_or_default();
            let label = labels[label_idx];
            (visible, group, label)
        })
        .collect()
}

fn generated_rows(seed: u64, count: usize) -> Vec<Row> {
    let labels = ["gain", "gain", "harm", "neutral"];
    let mut state = seed;
    (0..count)
        .map(|_| {
            let visible = json!(next_value(&mut state) % 5);
            let group = format!("g{}", next_value(&mut state) % 3);
            let label_idx =
                usize::try_from(next_value(&mut state) % (labels.len() as u64)).unwrap_or_default();
            let label = labels[label_idx];
            (visible, group, label)
        })
        .collect()
}

type Frontier = Vec<(usize, u64)>;

fn pareto(values: BTreeMap<usize, u64>) -> Frontier {
    let mut output = Vec::new();
    for (used, gains) in values {
        if output
            .last()
            .is_none_or(|(_, best): &(usize, u64)| gains > *best)
        {
            output.push((used, gains));
        }
    }
    output
}

fn brute(rows: &[Row], neutral: bool) -> (Frontier, Frontier) {
    let mut visible = Vec::<Value>::new();
    for row in rows {
        if !visible.contains(&row.0) {
            visible.push(row.0.clone());
        }
    }
    let mut by_harm = BTreeMap::<usize, u64>::new();
    let mut by_group = BTreeMap::<usize, u64>::new();
    for mask in 0_u64..(1_u64 << visible.len()) {
        let chosen: Vec<&Value> = visible
            .iter()
            .enumerate()
            .filter_map(|(index, value)| ((mask & (1_u64 << index)) != 0).then_some(value))
            .collect();
        let mut gains = 0_u64;
        let mut harms = 0_usize;
        let mut groups = BTreeSet::new();
        for (view, group, label) in rows {
            if !chosen.contains(&view) {
                continue;
            }
            if *label == "gain" {
                gains += 1;
            }
            if *label == "harm" || (neutral && *label == "neutral") {
                harms += 1;
                groups.insert(group.clone());
            }
        }
        by_harm
            .entry(harms)
            .and_modify(|current| *current = (*current).max(gains))
            .or_insert(gains);
        by_group
            .entry(groups.len())
            .and_modify(|current| *current = (*current).max(gains))
            .or_insert(gains);
    }
    (pareto(by_harm), pareto(by_group))
}

fn json_points(points: &[(usize, u64)]) -> Value {
    Value::Array(
        points
            .iter()
            .map(|(used, gain)| json!([used, gain]))
            .collect(),
    )
}

fn at(values: &Value, budget: usize, column: usize) -> u64 {
    let budget_u64 = u64::try_from(budget).unwrap_or(u64::MAX);
    values.as_array().map_or(0, |points| {
        points
            .iter()
            .filter(|point| {
                point
                    .get(0)
                    .and_then(Value::as_u64)
                    .is_some_and(|used| used <= budget_u64)
            })
            .filter_map(|point| point.get(column).and_then(Value::as_u64))
            .max()
            .unwrap_or(0)
    })
}

#[test]
fn exact_frontiers_match_every_class_subset() -> TestResult {
    for seed in 0..160_u64 {
        let rows = generated_rows(seed, 4 + usize::try_from(seed % 6)?);
        for neutral in [false, true] {
            let target = seed % 9;
            let report = score(&rows, neutral, Some(target))?;
            let (harms, groups) = brute(&rows, neutral);
            assert_eq!(report["harm_frontier"], json_points(&harms));
            assert_eq!(report["groups_exact"], json!(true));
            let expected_groups: Vec<Value> = groups
                .iter()
                .map(|(used, gain)| json!([used, gain, gain]))
                .collect();
            assert_eq!(report["group_frontier"], json!(expected_groups));
            let min_harms = harms
                .iter()
                .find_map(|(used, gain)| (*gain >= target).then_some(*used));
            let min_groups = groups
                .iter()
                .find_map(|(used, gain)| (*gain >= target).then_some(*used));
            assert_eq!(report["target"]["min_harms"], json!(min_harms));
            assert_eq!(
                report["target"]["min_groups"],
                json!([min_groups, min_groups])
            );
            assert_eq!(report["target"]["attainable"], json!(min_harms.is_some()));
        }
    }
    Ok(())
}

#[test]
fn capped_group_results_bracket_exhaustive_results() -> TestResult {
    let mut exercised = false;
    for seed in 200..400_u64 {
        let rows = generated_rows_varied(seed);
        let (views, labels) = panel(&rows);
        let report = evaluate_with_state_limit(&views, &labels, false, Some(6), true, 1)?;
        let (_, groups) = brute(&rows, false);
        exercised |= report["groups_exact"] == json!(false);
        for budget in 0..7_usize {
            let truth = at(&json_points(&groups), budget, 1);
            assert!(at(&report["group_frontier"], budget, 1) <= truth);
            assert!(truth <= at(&report["group_frontier"], budget, 2));
        }
        let needed = groups
            .iter()
            .find_map(|(used, gain)| (*gain >= 6).then_some(*used));
        let low = report["target"]["min_groups"][0].as_u64();
        let high = report["target"]["min_groups"][1].as_u64();
        match (needed, low, high) {
            (None, None, None) => {}
            (Some(needed), Some(low), Some(high)) => {
                let needed_u64 = u64::try_from(needed)?;
                assert!(low <= needed_u64 && needed_u64 <= high);
            }
            _ => return Err("attainability bounds disagree".into()),
        }
    }
    assert!(exercised, "the cap must produce a certified gap");
    Ok(())
}

#[test]
fn exact_types_boundaries_and_order_define_classes() -> TestResult {
    let pairs = [
        (json!(1), json!(true)),
        (json!(1), json!(1.0)),
        (json!(0), json!(false)),
        (json!(0.0), json!(-0.0)),
        (json!(null), json!("None;")),
        (json!(1), json!("1")),
        (json!(-1), json!(u64::MAX)),
        (json!([]), json!({})),
        (json!([1, 2]), json!([2, 1])),
        (json!(["a", "b"]), json!(["ab", ""])),
        (json!("e\u{301}"), json!("é")),
        (json!({"a": null}), json!({})),
        (json!("a\r\n"), json!("a\n")),
    ];
    for (left, right) in pairs {
        let distinct = score(
            &[
                (left.clone(), "g".to_owned(), "gain"),
                (right, "g".to_owned(), "harm"),
            ],
            false,
            None,
        )?;
        assert_eq!(distinct["zero_harm_gains"], json!(1));
        let same = score(
            &[
                (left.clone(), "g".to_owned(), "gain"),
                (left, "g".to_owned(), "harm"),
            ],
            false,
            None,
        )?;
        assert_eq!(same["zero_harm_gains"], json!(0));
    }

    let (views, labels) = panel(&[
        (json!({"a": 1, "b": 2}), "g".to_owned(), "gain"),
        (json!({"b": 2, "a": 1}), "g".to_owned(), "harm"),
    ]);
    assert_eq!(
        evaluate(&views, &labels, false, None, true)?["classes"],
        json!(2)
    );
    assert_eq!(
        evaluate(&views, &labels, false, None, false)?["classes"],
        json!(1)
    );
    assert_eq!(
        partition(
            &json!({
                "a": {"request": [1], "outcomes": 2},
                "b": {"request": 1, "outcomes": [2]},
                "c": {"request": [1], "outcomes": 3},
                "d": {"request": [2], "outcomes": 2},
                "e": {"request": [1], "outcomes": 2}
            }),
            true,
        )?,
        vec![vec!["a", "e"], vec!["b"], vec!["c"], vec!["d"]]
    );
    Ok(())
}

#[test]
fn hidden_metadata_cannot_split_an_observation_class() -> TestResult {
    let report = score(
        &[
            (json!("same"), "a".to_owned(), "gain"),
            (json!("same"), "b".to_owned(), "harm"),
        ],
        false,
        None,
    )?;
    assert_eq!(report["classes"], json!(1));
    assert_eq!(report["cross_group_classes"], json!(1));
    assert_eq!(report["zero_harm_gains"], json!(0));
    assert_eq!(report["harm_frontier"], json!([[0, 0], [1, 1]]));

    let leaked = score(
        &[
            (json!(["a", "same"]), "a".to_owned(), "gain"),
            (json!(["b", "same"]), "b".to_owned(), "harm"),
        ],
        false,
        None,
    )?;
    assert_eq!(leaked["zero_harm_gains"], json!(1));
    assert_eq!(leaked["cross_group_classes"], json!(0));
    Ok(())
}

#[test]
fn integer_frontier_is_not_a_greedy_ratio_or_interpolation() -> TestResult {
    let mut rows = vec![(json!("x"), "g".to_owned(), "gain"); 6];
    rows.push((json!("x"), "g".to_owned(), "harm"));
    for name in ["y", "z"] {
        rows.extend(vec![(json!(name), "g".to_owned(), "gain"); 10]);
        rows.extend(vec![(json!(name), "g".to_owned(), "harm"); 2]);
    }
    assert_eq!(
        score(&rows, false, None)?["harm_frontier"],
        json!([[0, 0], [1, 6], [2, 10], [3, 16], [4, 20], [5, 26]])
    );

    let mut midpoint = vec![(json!("x"), "g".to_owned(), "gain"); 3];
    midpoint.extend(vec![(json!("x"), "g".to_owned(), "harm"); 2]);
    let report = score(&midpoint, false, Some(1))?;
    assert_eq!(report["harm_frontier"], json!([[0, 0], [2, 3]]));
    assert_eq!(report["target"]["min_harms"], json!(2));
    Ok(())
}

#[test]
fn distinct_group_cost_and_neutral_rule_are_exact() -> TestResult {
    let mut rows = vec![(json!("x"), "a".to_owned(), "gain"); 2];
    rows.extend(vec![(json!("x"), "a".to_owned(), "harm"); 3]);
    rows.extend(vec![(json!("y"), "a".to_owned(), "gain"); 2]);
    rows.push((json!("y"), "b".to_owned(), "harm"));
    rows.push((json!("y"), "c".to_owned(), "harm"));
    let target = score(&rows, false, Some(2))?["target"].clone();
    assert_eq!(target["min_harms"], json!(2));
    assert_eq!(target["min_groups"], json!([1, 1]));

    let linked = [("x", "a", "b"), ("y", "b", "c"), ("z", "c", "a")]
        .into_iter()
        .flat_map(|(view, first, second)| {
            [
                (json!(view), first.to_owned(), "gain"),
                (json!(view), first.to_owned(), "harm"),
                (json!(view), second.to_owned(), "harm"),
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(
        score(&linked, false, None)?["group_frontier"],
        json!([[0, 0, 0], [2, 1, 1], [3, 3, 3]])
    );

    let neutral = [
        (json!("x"), "g".to_owned(), "gain"),
        (json!("x"), "g".to_owned(), "neutral"),
    ];
    assert_eq!(score(&neutral, false, None)?["zero_harm_gains"], json!(1));
    assert_eq!(
        score(&neutral, true, None)?["harm_frontier"],
        json!([[0, 0], [1, 1]])
    );
    assert_eq!(
        score(&neutral, false, Some(3))?["target"],
        json!({"gains": 3, "attainable": false, "min_harms": null, "min_groups": [null, null]})
    );
    Ok(())
}

#[test]
fn deep_and_nested_inputs_are_encoded_iteratively() -> TestResult {
    let mut deep = Value::Array(Vec::new());
    for _ in 0..5000 {
        deep = Value::Array(vec![deep]);
    }
    let mut views = Map::new();
    let mut entry = Map::new();
    entry.insert("request".to_owned(), deep);
    entry.insert("outcomes".to_owned(), json!([]));
    views.insert("c0".to_owned(), Value::Object(entry));
    let views = Value::Object(views);
    let labels = json!({"c0": {"group": "g", "label": "gain"}});
    let report = evaluate(&views, &labels, false, None, true)?;
    assert_eq!(report["classes"], json!(1));
    // Iteratively unwind the 5,000-deep JSON array so `serde_json::Value::drop`
    // does not recurse on the test thread stack after verifying iterative encoding.
    let mut views = views;
    if let Some(mut node) = views
        .as_object_mut()
        .and_then(|map| map.get_mut("c0"))
        .and_then(Value::as_object_mut)
        .and_then(|map| map.remove("request"))
    {
        while let Value::Array(mut items) = node {
            match items.pop() {
                Some(child) => node = child,
                None => break,
            }
        }
    }
    let shared = json!([[1], [1]]);
    let copied = json!([[1], [1]]);
    assert_eq!(
        score(
            &[
                (shared, "g".to_owned(), "gain"),
                (copied, "h".to_owned(), "harm"),
            ],
            false,
            None,
        )?["classes"],
        json!(1)
    );
    Ok(())
}

#[test]
fn malformed_views_labels_and_arguments_are_refused() -> TestResult {
    let (views, labels) = panel(&[
        (json!("x"), "g".to_owned(), "gain"),
        (json!("y"), "g".to_owned(), "harm"),
    ]);
    assert!(evaluate(&json!({}), &labels, false, None, true).is_err());
    assert!(evaluate(&views, &json!({}), false, None, true).is_err());
    let mut extra = labels.clone();
    extra["c9"] = json!({"group": "g", "label": "gain"});
    assert!(evaluate(&views, &extra, false, None, true).is_err());
    let mut wrong_view = views.clone();
    wrong_view["c1"]["group"] = json!("g");
    assert!(evaluate(&wrong_view, &labels, false, None, true).is_err());
    for replacement in [
        json!({"group": "g", "label": "loss"}),
        json!({"group": " ", "label": "harm"}),
        json!({"group": true, "label": "harm"}),
        json!({"group": "g", "label": "harm", "extra": 1}),
        json!(null),
    ] {
        let mut malformed = labels.clone();
        malformed["c1"] = replacement;
        assert!(evaluate(&views, &malformed, false, None, true).is_err());
    }
    assert!(evaluate_with_state_limit(&views, &labels, false, None, true, 0).is_err());
    let mut blank = views.clone();
    if let Some(object) = blank.as_object_mut() {
        let row = object.remove("c0").ok_or("missing fixture")?;
        object.insert(" ".to_owned(), row);
    }
    assert!(evaluate(&blank, &labels, false, None, true).is_err());
    Ok(())
}
