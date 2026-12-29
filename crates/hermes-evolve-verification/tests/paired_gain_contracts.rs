//! Library and command contracts for conservative paired development-pilot gains.

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_verification::cli::{CliOutcome, CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::json::parse_unique;
use hermes_evolve_verification::paired_gain::bound;
use serde_json::{Map, Value, json};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
type TestResult = AnyResult<()>;
type Cell = (Option<bool>, Option<bool>);

fn object_mut(value: &mut Value) -> AnyResult<&mut Map<String, Value>> {
    value
        .as_object_mut()
        .ok_or_else(|| "expected object".into())
}

fn array_mut(value: &mut Value) -> AnyResult<&mut Vec<Value>> {
    value.as_array_mut().ok_or_else(|| "expected array".into())
}

fn object(value: &Value) -> AnyResult<&Map<String, Value>> {
    value.as_object().ok_or_else(|| "expected object".into())
}

fn array(value: &Value) -> AnyResult<&Vec<Value>> {
    value.as_array().ok_or_else(|| "expected array".into())
}

fn field_mut<'a>(value: &'a mut Value, field: &str) -> AnyResult<&'a mut Value> {
    object_mut(value)?
        .get_mut(field)
        .ok_or_else(|| format!("missing field {field}").into())
}

fn episodes_mut(value: &mut Value) -> AnyResult<&mut Vec<Value>> {
    array_mut(field_mut(value, "episodes")?)
}

fn episode(index: usize, case: &str, model: &str, arm: &str, passed: Option<bool>) -> Value {
    let mut row = json!({
        "id": format!("e{index:02}"),
        "case": case,
        "model": model,
        "arm": arm,
        "ended": if passed.is_none() { "transport" } else { "done" },
        "refusal": null,
        "exposure": {"level": if arm == "pointer" { "absent" } else { "na" }},
        "passed": passed,
    });
    if let Some(passed) = passed
        && let Some(object) = row.as_object_mut()
    {
        object.extend([
            ("answer_correct".to_owned(), Value::from(passed)),
            ("collateral".to_owned(), Value::from(false)),
            ("needless_edit".to_owned(), Value::from(false)),
            ("grader_pass".to_owned(), Value::from(passed)),
            ("layout_kept".to_owned(), Value::from(true)),
        ]);
    }
    row
}

fn panel(outcomes: &[Cell], models: &[&str]) -> AnyResult<(Value, Value)> {
    if models.is_empty() || !outcomes.len().is_multiple_of(models.len()) {
        return Err("outcomes must contain complete model groups".into());
    }
    let cases = (0..outcomes.len() / models.len())
        .map(|index| format!("c{index}"))
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    for case in &cases {
        for model in models {
            for arm in ["pointer", "none"] {
                rows.push(json!([case, model, arm]));
            }
        }
    }
    let plan = json!({
        "freeze_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "cases": cases,
        "models": models,
        "arms": ["none", "pointer"],
        "treatment": "pointer",
        "control": "none",
        "rows": rows,
    });
    let flat = outcomes
        .iter()
        .flat_map(|(treatment, control)| [*treatment, *control])
        .collect::<Vec<_>>();
    let mut episodes = Vec::new();
    for (row_index, row) in array(object(&plan)?.get("rows").ok_or("missing rows")?)?
        .iter()
        .enumerate()
    {
        let cells = array(row)?;
        let case = cells
            .first()
            .and_then(Value::as_str)
            .ok_or("missing case")?;
        let model = cells
            .get(1)
            .and_then(Value::as_str)
            .ok_or("missing model")?;
        let arm = cells.get(2).and_then(Value::as_str).ok_or("missing arm")?;
        let passed = flat.get(row_index).copied().ok_or("missing outcome")?;
        episodes.push(episode(row_index, case, model, arm, passed));
    }
    let verdict = json!({
        "kind": "dev-pilot",
        "freeze_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "seal": "c".repeat(64),
        "cached": {},
        "episodes": episodes,
    });
    Ok((plan, verdict))
}

fn one_panel(outcomes: &[Cell]) -> AnyResult<(Value, Value)> {
    panel(outcomes, &["m"])
}

fn possible_totals(shown: &[Cell]) -> BTreeSet<i64> {
    fn visit(shown: &[Cell], index: usize, treatment: i64, control: i64, out: &mut BTreeSet<i64>) {
        let Some((a, b)) = shown.get(index) else {
            out.insert(treatment - control);
            return;
        };
        let left = a.map_or_else(|| vec![true, false], |value| vec![value]);
        let right = b.map_or_else(|| vec![true, false], |value| vec![value]);
        for a_value in left {
            for b_value in &right {
                visit(
                    shown,
                    index + 1,
                    treatment + i64::from(a_value),
                    control + i64::from(*b_value),
                    out,
                );
            }
        }
    }
    let mut out = BTreeSet::new();
    visit(shown, 0, 0, 0, &mut out);
    out
}

fn gain_bounds(report: &Value) -> AnyResult<(i64, i64)> {
    let gains = array(
        object(report)?
            .get("gain_total")
            .ok_or("missing gain_total")?,
    )?;
    let lower = gains
        .first()
        .and_then(Value::as_i64)
        .ok_or("missing lower gain")?;
    let upper = gains
        .get(1)
        .and_then(Value::as_i64)
        .ok_or("missing upper gain")?;
    Ok((lower, upper))
}

#[test]
fn bounds_are_exactly_the_possible_totals() -> TestResult {
    let cells = [
        (Some(true), Some(true)),
        (Some(true), Some(false)),
        (Some(true), None),
        (Some(false), Some(true)),
        (Some(false), Some(false)),
        (Some(false), None),
        (None, Some(true)),
        (None, Some(false)),
        (None, None),
    ];
    for n in 1..=3_usize {
        for encoded in 0..cells.len().pow(n.try_into()?) {
            let mut value = encoded;
            let mut shown = Vec::with_capacity(n);
            for _ in 0..n {
                let cell = cells
                    .get(value % cells.len())
                    .copied()
                    .ok_or("missing cell")?;
                shown.push(cell);
                value /= cells.len();
            }
            let (plan, verdict) = one_panel(&shown)?;
            let report = bound(&plan, &verdict)?;
            assert_eq!(
                object(&report)?.get("pairs").and_then(Value::as_u64),
                Some(u64::try_from(n).map_err(|_| "pair count does not fit u64")?)
            );
            let (lower, upper) = gain_bounds(&report)?;
            let actual = (lower..=upper).collect::<BTreeSet<_>>();
            assert_eq!(actual, possible_totals(&shown), "outcomes: {shown:?}");
        }
    }
    Ok(())
}

#[test]
fn models_keep_their_pairs_and_labels_do_not_matter() -> TestResult {
    let (plan, mut verdict) = panel(
        &[
            (Some(true), Some(false)),
            (None, None),
            (Some(true), Some(false)),
            (None, Some(true)),
        ],
        &["x", "y"],
    )?;
    let report = bound(&plan, &verdict)?;
    assert_eq!(gain_bounds(&report)?, (0, 3));
    assert_eq!(
        object(&report)?.get("pairs").and_then(Value::as_u64),
        Some(4)
    );
    assert_eq!(
        object(&report)?.get("unscored"),
        Some(&json!({"treatment": 2, "control": 1}))
    );
    let by_model = object(object(&report)?.get("by_model").ok_or("missing by_model")?)?;
    assert_eq!(gain_bounds(by_model.get("x").ok_or("missing x")?)?, (2, 2));
    assert_eq!(
        by_model.get("y"),
        Some(&json!({
            "pairs": 2,
            "gain_total": [-2, 1],
            "unscored": {"treatment": 2, "control": 1}
        }))
    );
    for level in ["absent", "partial", "full", "unknown"] {
        for (index, row) in episodes_mut(&mut verdict)?.iter_mut().enumerate() {
            if index % 2 == 0 {
                object_mut(field_mut(row, "exposure")?)?
                    .insert("level".to_owned(), Value::from(level));
            }
        }
        assert_eq!(bound(&plan, &verdict)?, report);
    }
    Ok(())
}

#[test]
fn limits_and_refused_edits_are_failures() -> TestResult {
    let (plan, mut verdict) = one_panel(&[(Some(true), Some(false))])?;
    object_mut(
        episodes_mut(&mut verdict)?
            .first_mut()
            .ok_or("missing episode")?,
    )?
    .extend([
        ("ended".to_owned(), Value::from("request-cap")),
        ("passed".to_owned(), Value::from(false)),
    ]);
    assert_eq!(gain_bounds(&bound(&plan, &verdict)?)?, (0, 0));
    let mut refused = episode(0, "c0", "m", "pointer", None);
    object_mut(&mut refused)?.extend([
        ("ended".to_owned(), Value::from("done")),
        ("refusal".to_owned(), Value::from("symlink")),
        ("passed".to_owned(), Value::from(false)),
    ]);
    let episodes = episodes_mut(&mut verdict)?;
    let Some(first) = episodes.first_mut() else {
        return Err("missing episode".into());
    };
    *first = refused;
    assert_eq!(gain_bounds(&bound(&plan, &verdict)?)?, (0, 0));
    Ok(())
}

type Mutation = fn(&mut Value, &mut Value) -> AnyResult<()>;

fn mutate_episode(verdict: &mut Value, index: usize, field: &str, value: Value) -> AnyResult<()> {
    let episodes = episodes_mut(verdict)?;
    let row = episodes.get_mut(index).ok_or("missing episode")?;
    object_mut(row)?.insert(field.to_owned(), value);
    Ok(())
}

fn replace_episode(verdict: &mut Value, index: usize, row: Value) -> AnyResult<()> {
    let episodes = episodes_mut(verdict)?;
    let target = episodes.get_mut(index).ok_or("missing episode")?;
    *target = row;
    Ok(())
}

fn bad_cases() -> Vec<(&'static str, Mutation)> {
    vec![
        ("missing episode", |_plan, verdict| {
            let _dropped = episodes_mut(verdict)?.pop();
            Ok(())
        }),
        ("extra episode", |_plan, verdict| {
            let copied = episodes_mut(verdict)?
                .first()
                .cloned()
                .ok_or("missing episode")?;
            episodes_mut(verdict)?.push(copied);
            Ok(())
        }),
        ("duplicate cell", |_plan, verdict| {
            let mut copied = episodes_mut(verdict)?
                .first()
                .cloned()
                .ok_or("missing episode")?;
            object_mut(&mut copied)?.insert("id".to_owned(), Value::from("e01"));
            replace_episode(verdict, 1, copied)
        }),
        ("reordered", |_plan, verdict| {
            episodes_mut(verdict)?.reverse();
            Ok(())
        }),
        ("relabelled model", |_plan, verdict| {
            mutate_episode(verdict, 0, "model", Value::from("other"))
        }),
        ("swapped arms", |_plan, verdict| {
            for (index, arm) in ["none", "pointer"].into_iter().enumerate() {
                mutate_episode(verdict, index, "arm", Value::from(arm))?;
            }
            Ok(())
        }),
        ("scored transport", |_plan, verdict| {
            mutate_episode(verdict, 0, "ended", Value::from("transport"))
        }),
        ("scored wrong route", |_plan, verdict| {
            let mut row = episode(0, "c0", "m", "pointer", None);
            object_mut(&mut row)?.insert("passed".to_owned(), Value::from(true));
            replace_episode(verdict, 0, row)
        }),
        ("missing called failure", |_plan, verdict| {
            let mut row = episode(0, "c0", "m", "pointer", None);
            object_mut(&mut row)?.insert("passed".to_owned(), Value::from(false));
            replace_episode(verdict, 0, row)
        }),
        ("failure called missing", |_plan, verdict| {
            mutate_episode(verdict, 1, "passed", Value::Null)
        }),
        ("integer pass", |_plan, verdict| {
            mutate_episode(verdict, 0, "passed", Value::from(1))
        }),
        ("contradictory pass", |_plan, verdict| {
            mutate_episode(verdict, 0, "answer_correct", Value::from(false))
        }),
        ("unknown exposure", |_plan, verdict| {
            mutate_episode(verdict, 0, "exposure", json!({"level": "read"}))
        }),
        ("holdout kind", |_plan, verdict| {
            object_mut(verdict)?.insert("kind".to_owned(), Value::from("holdout"));
            Ok(())
        }),
        ("other freeze", |_plan, verdict| {
            object_mut(verdict)?.insert("freeze_sha256".to_owned(), Value::from("d".repeat(64)));
            Ok(())
        }),
        ("other grader", |_plan, verdict| {
            object_mut(verdict)?.insert("grader_sha256".to_owned(), Value::from("d".repeat(64)));
            Ok(())
        }),
        ("case never run", |plan, verdict| {
            drop(array_mut(field_mut(plan, "rows")?)?.drain(2..4));
            drop(episodes_mut(verdict)?.drain(2..4));
            Ok(())
        }),
        ("arm never run", |plan, _verdict| {
            array_mut(field_mut(plan, "arms")?)?.push(Value::from("skill"));
            Ok(())
        }),
        ("repeated plan row", |plan, _verdict| {
            let rows = array_mut(field_mut(plan, "rows")?)?;
            let copied = rows.first().cloned().ok_or("missing plan row")?;
            let target = rows.get_mut(1).ok_or("missing second plan row")?;
            *target = copied;
            Ok(())
        }),
        ("repeated case", |plan, _verdict| {
            array_mut(field_mut(plan, "cases")?)?.push(Value::from("c0"));
            Ok(())
        }),
        ("same arm twice", |plan, _verdict| {
            object_mut(plan)?.insert("control".to_owned(), Value::from("pointer"));
            Ok(())
        }),
    ]
}

#[test]
fn refusals_match_every_upstream_case() -> TestResult {
    for (name, mutate) in bad_cases() {
        let (mut plan, mut verdict) =
            one_panel(&[(Some(true), Some(false)), (Some(false), Some(true))])?;
        let _ = bound(&plan, &verdict)?;
        mutate(&mut plan, &mut verdict)?;
        assert!(bound(&plan, &verdict).is_err(), "accepted {name}");
    }
    Ok(())
}

struct MemoryTransport {
    files: BTreeMap<String, Vec<u8>>,
}

impl MemoryTransport {
    fn new(plan: &str, verdict: &str) -> Self {
        let files = BTreeMap::from([
            ("plan.json".to_owned(), plan.as_bytes().to_vec()),
            ("verdict.json".to_owned(), verdict.as_bytes().to_vec()),
        ]);
        Self { files }
    }
}

impl CliTransport for MemoryTransport {
    fn read(&self, path: &str) -> VResult<String> {
        let bytes = self.read_bytes(path)?;
        String::from_utf8(bytes)
            .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))
    }

    fn read_bytes(&self, path: &str) -> VResult<Vec<u8>> {
        self.files
            .get(path)
            .cloned()
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))
    }

    fn write(&self, _path: &str, _text: &str, _exclusive: bool) -> VResult<()> {
        Err(VerificationError::Value(
            "read-only test transport".to_owned(),
        ))
    }
}

fn execute(plan: &str, verdict: &str, digest: &str) -> CliOutcome {
    let args = [
        "paired-gain",
        "verdict.json",
        "--plan",
        "plan.json",
        "--plan-sha256",
        digest,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    run_with_transport(&args, &MemoryTransport::new(plan, verdict))
}

fn execute_values(plan: &Value, verdict: &Value, digest: &str) -> AnyResult<CliOutcome> {
    Ok(execute(
        &serde_json::to_string(plan)?,
        &serde_json::to_string(verdict)?,
        digest,
    ))
}

fn assert_refused(outcome: &CliOutcome) {
    assert_eq!(outcome.exit_code, 2, "stderr: {}", outcome.stderr);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure:"));
}

#[test]
fn cli_needs_the_recorded_plan() -> TestResult {
    let (plan, verdict) = one_panel(&[(None, Some(false)), (Some(true), Some(false))])?;
    let plan_text = serde_json::to_string(&plan)?;
    let verdict_text = serde_json::to_string(&verdict)?;
    let pinned = sha256(plan_text.as_bytes());
    let accepted = execute(&plan_text, &verdict_text, &pinned);
    assert_eq!(accepted.exit_code, 0, "stderr: {}", accepted.stderr);
    assert_eq!(accepted.stderr, "");
    let report = parse_unique(&accepted.stdout)?;
    assert_eq!(gain_bounds(&report)?, (1, 2));
    assert_eq!(
        object(&report)?.get("plan_sha256").and_then(Value::as_str),
        Some(pinned.as_str())
    );
    assert!(
        object(&report)?
            .get("scope")
            .and_then(Value::as_str)
            .is_some_and(|scope| scope.contains("not a causal"))
    );
    assert_eq!(
        object(&report)?
            .get("verdict_sha256")
            .and_then(Value::as_str),
        Some(sha256(verdict_text.as_bytes()).as_str())
    );

    let (small, scored) = one_panel(&[(Some(true), Some(false))])?;
    let small_text = serde_json::to_string(&small)?;
    let scored_text = serde_json::to_string(&scored)?;
    let small_digest = sha256(small_text.as_bytes());
    assert_eq!(
        execute(&small_text, &scored_text, &small_digest).exit_code,
        0
    );
    assert_refused(&execute(&small_text, &scored_text, &pinned));

    let serialized = serde_json::to_string(&verdict)?;
    let duplicate = format!(
        "{{\"kind\": \"dev-pilot\", {}",
        serialized
            .strip_prefix('{')
            .ok_or("expected verdict object")?
    );
    for invalid in [duplicate, "[".repeat(100_000), "[]".to_owned()] {
        assert_refused(&execute(&plan_text, &invalid, &pinned));
    }
    Ok(())
}

#[test]
fn cli_rejects_duplicate_keys_numeric_booleans_and_bad_arguments() -> TestResult {
    let (mut plan, mut verdict) = one_panel(&[(Some(true), Some(false))])?;
    let pinned = sha256(serde_json::to_string(&plan)?.as_bytes());
    for (field, value) in [
        ("passed", json!(1.0)),
        ("answer_correct", json!(0)),
        ("collateral", json!(0.0)),
        ("layout_kept", json!(1)),
    ] {
        mutate_episode(&mut verdict, 0, field, value)?;
        let outcome = execute_values(&plan, &verdict, &pinned)?;
        assert_refused(&outcome);
        let (_, original) = one_panel(&[(Some(true), Some(false))])?;
        verdict = original;
    }
    array_mut(field_mut(&mut plan, "cases")?)?.push(Value::from("\u{1c}"));
    let changed_plan = serde_json::to_string(&plan)?;
    let changed_digest = sha256(changed_plan.as_bytes());
    assert_refused(&execute(
        &changed_plan,
        &serde_json::to_string(&verdict)?,
        &changed_digest,
    ));

    let missing = run_with_transport(
        &["paired-gain".to_owned(), "verdict.json".to_owned()],
        &MemoryTransport::new("{}", "{}"),
    );
    assert_refused(&missing);
    Ok(())
}
