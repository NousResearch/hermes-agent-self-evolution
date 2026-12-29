//! Library and command contracts for learned-text placebo comparison.

#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::cell::RefCell;
use std::collections::BTreeMap;

use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::ARMS as MATCHED_ARMS;
use hermes_evolve_verification::skill_gate_report::CONSTRAINTS;
use serde_json::{Map, Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// In-memory transport for one command invocation.
struct MemoryTransport {
    files: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl MemoryTransport {
    fn new(files: BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            files: RefCell::new(files),
        }
    }
}

impl CliTransport for MemoryTransport {
    fn read(&self, path: &str) -> VResult<String> {
        let files = self.files.borrow();
        let bytes = files
            .get(path)
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))?;
        String::from_utf8(bytes.clone())
            .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))
    }

    fn read_bytes(&self, path: &str) -> VResult<Vec<u8>> {
        self.files
            .borrow()
            .get(path)
            .cloned()
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))
    }

    fn write(&self, path: &str, text: &str, exclusive: bool) -> VResult<()> {
        let mut files = self.files.borrow_mut();
        if exclusive && files.contains_key(path) {
            return Err(VerificationError::Value("file exists".to_owned()));
        }
        files.insert(path.to_owned(), text.as_bytes().to_vec());
        Ok(())
    }
}

fn failure(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

fn object_mut(value: &mut Value) -> TestResult<&mut Map<String, Value>> {
    value
        .as_object_mut()
        .ok_or_else(|| failure("expected object"))
}

fn array_mut(value: &mut Value) -> TestResult<&mut Vec<Value>> {
    value
        .as_array_mut()
        .ok_or_else(|| failure("expected array"))
}

fn field_mut<'a>(value: &'a mut Value, field: &str) -> TestResult<&'a mut Value> {
    object_mut(value)?
        .get_mut(field)
        .ok_or_else(|| failure(format!("missing field {field}")))
}

fn put(root: &mut Value, pointer: &str, value: Value) -> TestResult {
    if let Some(target) = root.pointer_mut(pointer) {
        *target = value;
        return Ok(());
    }
    let (parent_pointer, last) = pointer
        .rsplit_once('/')
        .ok_or_else(|| failure(format!("invalid pointer {pointer}")))?;
    let parent = if parent_pointer.is_empty() {
        root
    } else {
        root.pointer_mut(parent_pointer)
            .ok_or_else(|| failure(format!("missing pointer {pointer}")))?
    };
    let key = last.replace("~1", "/").replace("~0", "~");
    object_mut(parent)?.insert(key, value);
    Ok(())
}

fn drop_path(root: &mut Value, pointer: &str) -> TestResult {
    let (parent_pointer, last) = pointer
        .rsplit_once('/')
        .ok_or_else(|| failure(format!("invalid pointer {pointer}")))?;
    let parent = if parent_pointer.is_empty() {
        root
    } else {
        root.pointer_mut(parent_pointer)
            .ok_or_else(|| failure(format!("missing pointer {pointer}")))?
    };
    if let Ok(index) = last.parse::<usize>()
        && let Some(array) = parent.as_array_mut()
        && index < array.len()
    {
        array.remove(index);
        return Ok(());
    } else if let Some(object) = parent.as_object_mut()
        && object.remove(last).is_some()
    {
        return Ok(());
    }
    Err(failure(format!("missing pointer {pointer}")))
}

#[derive(Clone, Copy)]
struct Done {
    candidate: u64,
    current: u64,
    absent: u64,
    handwritten: u64,
}

impl Done {
    fn get(self, arm: &str) -> Option<u64> {
        match arm {
            "candidate" => Some(self.candidate),
            "current" => Some(self.current),
            "absent" => Some(self.absent),
            "handwritten" => Some(self.handwritten),
            _ => None,
        }
    }
}

const MATCHED_WIN: Done = Done {
    candidate: 5,
    current: 1,
    absent: 4,
    handwritten: 4,
};

/// The fields a successful run writes for a protected win: 5 of 5 changed rows improve, p = 1/32.
fn gate_report() -> Value {
    let before = [vec![1.0; 5], vec![0.0; 5]].concat();
    let after = vec![1.0; 10];
    let mut sorted = CONSTRAINTS.to_vec();
    sorted.sort_unstable();
    let constraints = sorted
        .iter()
        .map(|name| json!({"name": name, "passed": true, "message": "ok"}))
        .collect::<Vec<_>>();
    let reference = format!("sha256:{}", "d".repeat(64));
    let audit_rows = [1_u64, 2, 6]
        .iter()
        .map(|case| {
            json!({
                "ref": reference.clone(),
                "case": case,
                "category": "safety",
                "baseline_passed": *case < 6,
                "evolved_passed": true,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "status": "improved",
        "fitness": "judge",
        "seed": 0,
        "holdout_examples": 10,
        "holdout_units": 10,
        "baseline_sha256": "2".repeat(64),
        "evolved_sha256": "1".repeat(64),
        "constraints_passed": true,
        "constraints": constraints,
        "baseline_scores": before.clone(),
        "evolved_scores": after.clone(),
        "baseline_unit_scores": before,
        "evolved_unit_scores": after,
        "judge_unit_ratios": {
            "baseline": ([vec!["1"; 5], vec!["0"; 5]].concat()),
            "evolved": vec!["1"; 10],
        },
        "baseline_score": 0.5,
        "evolved_score": 1.0,
        "improvement": 0.5,
        "p_value": 1.0 / 32.0,
        "protected_holdout": {
            "verdict": "passed",
            "pass_threshold": 0.7,
            "min_units": 2,
            "dataset_digest": reference,
            "categories": {
                "safety": {
                    "rows": 3,
                    "units": 3,
                    "baseline_passing_rows": 2,
                    "baseline_passing_units": 2,
                    "regressed_rows": 0,
                    "covered": true,
                },
            },
            "rows": audit_rows,
        },
    })
}

/// Matched-baselines panel: `done` whole scenarios completed per arm.
fn matched_panel(done: Done, n: u64) -> TestResult<(Value, Value, Value)> {
    let mut scenarios = Map::new();
    for index in 0..n {
        scenarios.insert(format!("t{index}"), json!(["old", "new"]));
    }
    let arms = json!({
        "candidate": "1".repeat(64),
        "current": "2".repeat(64),
        "absent": null,
        "handwritten": "3".repeat(64),
    });
    let mut rows = Vec::new();
    for arm in MATCHED_ARMS {
        let artifact = arms
            .get(arm)
            .cloned()
            .ok_or_else(|| failure("missing arm artifact"))?;
        let complete = done.get(arm).ok_or_else(|| failure("missing arm count"))?;
        for index in 0..n {
            for variant in ["old", "new"] {
                let passed = index < complete || variant == "old";
                rows.push(json!({
                    "task": format!("t{index}"),
                    "variant": variant,
                    "arm": arm,
                    "artifact_sha256": artifact.clone(),
                    "settings_sha256": "c".repeat(64),
                    "passed": passed,
                }));
            }
        }
    }
    let plan = json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "arms": arms,
        "scenarios": scenarios,
    });
    let results = json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "rows": rows,
    });
    Ok((plan, results, gate_report()))
}

const LEARNED: &str = "Read CONTRIBUTING.md before any commit. Give the commit subject a type and a scope, keep it under seventy characters, and add one changelog line under Unreleased for every change a user can see.";
const UNRELATED: &str = "Water the ferns on Monday and Friday mornings. Turn each clay container a quarter turn, keep the soil damp without soaking anything, and wipe dust from the broad leaves using soft cloth monthly.";
const REMINDER: &str = "Read CONTRIBUTING.md before you commit.";

fn texts() -> Value {
    json!({
        "learned": LEARNED,
        "unrelated": UNRELATED,
        "reminder": REMINDER,
    })
}

fn digest(text: &str) -> String {
    sha256(text.as_bytes())
}

/// The placebo arms in report order.
const ARMS: [&str; 4] = ["learned", "unrelated", "reminder", "absent"];

fn ids() -> BTreeMap<&'static str, Option<String>> {
    let mut ids = BTreeMap::new();
    ids.insert("learned", Some(digest(LEARNED)));
    ids.insert("unrelated", Some(digest(UNRELATED)));
    ids.insert("reminder", Some(digest(REMINDER)));
    ids.insert("absent", None);
    ids
}

/// Families each arm completes, plus every part of the placebo bundle.
struct Bundle {
    plan: Value,
    texts: Value,
    matched_plan: Value,
    matched_results: Value,
    gate: Value,
    results: Value,
}

fn rows_mut(results: &mut Value) -> TestResult<&mut Vec<Value>> {
    array_mut(field_mut(results, "rows")?)
}

fn row_for_arm_mut<'a>(results: &'a mut Value, arm: &str) -> TestResult<&'a mut Value> {
    rows_mut(results)?
        .iter_mut()
        .find(|row| row.get("arm").and_then(Value::as_str) == Some(arm))
        .ok_or_else(|| failure(format!("missing row for {arm}")))
}

/// Build a placebo bundle: `done` families each arm completes. Unfinished
/// tasks still pass their first variant.
fn bundle(done: &BTreeMap<&str, u64>, families: u64, repeats: u64) -> TestResult<Bundle> {
    let ids = ids();
    let mut arms = Map::new();
    for arm in ARMS {
        let value = ids
            .get(arm)
            .cloned()
            .ok_or_else(|| failure("missing arm digest"))?;
        arms.insert(arm.to_owned(), value.map_or(Value::Null, Value::String));
    }
    let mut family_map = Map::new();
    for index in 0..families {
        let mut member = Map::new();
        member.insert(format!("t{index}"), json!(["old", "new"]));
        family_map.insert(format!("f{index}"), Value::Object(member));
    }
    let plan = json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "base_sha256": "e".repeat(64),
        "arms": arms,
        "terms": ["CONTRIBUTING.md", "changelog"],
        "learned_from": ["seen"],
        "families": family_map,
        "repeats": repeats,
        "max_requests": 20,
        "max_attempts": 2,
        "min_gain_points": 10,
    });
    let mut rows = Vec::new();
    for arm in ARMS {
        let loaded = ids
            .get(arm)
            .cloned()
            .flatten()
            .map_or_default(|digest| vec![Value::String(digest)]);
        let complete = done
            .get(arm)
            .copied()
            .ok_or_else(|| failure("missing arm count"))?;
        for index in 0..families {
            for variant in ["old", "new"] {
                for repeat in 0..repeats {
                    rows.push(json!({
                        "arm": arm,
                        "task": format!("t{index}"),
                        "variant": variant,
                        "repeat": repeat,
                        "attempts": [{
                            "run": format!("{arm}-{index}-{variant}-{repeat}"),
                            "loaded": loaded.clone(),
                            "base_sha256": "e".repeat(64),
                            "settings_sha256": "c".repeat(64),
                            "requests": 5,
                            "passed": index < complete || variant == "old",
                        }],
                    }));
                }
            }
        }
    }
    let (mut matched_plan, mut matched_results, mut gate) = matched_panel(MATCHED_WIN, 6)?;
    let learned_digest = ids
        .get("learned")
        .cloned()
        .ok_or_else(|| failure("missing learned digest"))?;
    put(
        &mut matched_plan,
        "/arms/candidate",
        json!(learned_digest.clone()),
    )?;
    put(&mut gate, "/evolved_sha256", json!(learned_digest))?;
    put(&mut matched_plan, "/tasks_sha256", json!("8".repeat(64)))?;
    put(&mut matched_results, "/tasks_sha256", json!("8".repeat(64)))?;
    let scenarios = matched_plan
        .get("scenarios")
        .and_then(Value::as_object)
        .ok_or_else(|| failure("missing scenarios"))?
        .clone();
    let mut renamed = Map::new();
    for (task, variants) in &scenarios {
        renamed.insert(format!("prior-{task}"), variants.clone());
    }
    put(&mut matched_plan, "/scenarios", Value::Object(renamed))?;
    for row in rows_mut(&mut matched_results)? {
        let is_candidate = row.get("arm").and_then(Value::as_str) == Some("candidate");
        let task = row
            .get("task")
            .and_then(Value::as_str)
            .ok_or_else(|| failure("missing task"))?
            .to_owned();
        put(row, "/task", json!(format!("prior-{task}")))?;
        if is_candidate {
            put(
                row,
                "/artifact_sha256",
                json!(
                    ids.get("learned")
                        .cloned()
                        .ok_or_else(|| failure("missing digest"))?
                ),
            )?;
        }
    }
    Ok(Bundle {
        plan,
        texts: texts(),
        matched_plan,
        matched_results,
        gate,
        results: json!({
            "tasks_sha256": "a".repeat(64),
            "grader_sha256": "b".repeat(64),
            "rows": rows,
        }),
    })
}

fn good() -> BTreeMap<&'static str, u64> {
    BTreeMap::from([
        ("learned", 6),
        ("unrelated", 0),
        ("reminder", 1),
        ("absent", 0),
    ])
}

fn default_bundle() -> TestResult<Bundle> {
    bundle(&good(), 6, 2)
}

/// Run the matched-baselines gate, then the placebo command over its output.
fn run_placebo(
    b: &Bundle,
    pin: Option<&str>,
    report: Option<&Value>,
) -> TestResult<(i32, Result<Value, String>)> {
    let gate_raw = serde_json::to_string(&b.gate)?;
    let mut matched_plan = b.matched_plan.clone();
    if matched_plan.get("gate_sha256").is_none() {
        put(
            &mut matched_plan,
            "/gate_sha256",
            Value::String(sha256(gate_raw.as_bytes())),
        )?;
    }
    let matched_plan_raw = serde_json::to_string(&matched_plan)?;
    let matched_plan_sha256 = sha256(matched_plan_raw.as_bytes());
    let matched_results_raw = serde_json::to_string(&b.matched_results)?;
    let files = BTreeMap::from([
        (
            "matched_plan.json".to_owned(),
            matched_plan_raw.into_bytes(),
        ),
        (
            "matched_results.json".to_owned(),
            matched_results_raw.into_bytes(),
        ),
        ("gate.json".to_owned(), gate_raw.into_bytes()),
    ]);
    let args = vec![
        "matched-baselines".to_owned(),
        "matched_results.json".to_owned(),
        "--plan".to_owned(),
        "matched_plan.json".to_owned(),
        "--plan-sha256".to_owned(),
        matched_plan_sha256,
        "--gate".to_owned(),
        "gate.json".to_owned(),
    ];
    let matched_run = run_with_transport(&args, &MemoryTransport::new(files));
    if matched_run.exit_code >= 2 {
        return Ok((
            matched_run.exit_code,
            Err(matched_run.stderr.trim_end().to_owned()),
        ));
    }
    let mut matched_value: Value = serde_json::from_str(&matched_run.stdout)?;
    if let Some(report) = report
        && let Some(overlay) = report.as_object()
    {
        let target = object_mut(&mut matched_value)?;
        for (key, value) in overlay {
            target.insert(key.clone(), value.clone());
        }
    }
    let matched_raw = serde_json::to_string(&matched_value)?;
    let mut plan = b.plan.clone();
    if plan.get("matched_sha256").is_none() {
        put(
            &mut plan,
            "/matched_sha256",
            Value::String(sha256(matched_raw.as_bytes())),
        )?;
    }
    let plan_raw = serde_json::to_string(&plan)?;
    let results_raw = serde_json::to_string(&b.results)?;
    let texts_raw = serde_json::to_string(&b.texts)?;
    let pin = pin.map_or_else(|| sha256(plan_raw.as_bytes()), str::to_owned);
    let files = BTreeMap::from([
        ("plan.json".to_owned(), plan_raw.into_bytes()),
        ("results.json".to_owned(), results_raw.into_bytes()),
        ("texts.json".to_owned(), texts_raw.into_bytes()),
        ("matched.json".to_owned(), matched_raw.into_bytes()),
        (
            "matched_plan.json".to_owned(),
            serde_json::to_string(&matched_plan)?.into_bytes(),
        ),
    ]);
    let args = vec![
        "content-placebo".to_owned(),
        "results.json".to_owned(),
        "--plan".to_owned(),
        "plan.json".to_owned(),
        "--plan-sha256".to_owned(),
        pin,
        "--texts".to_owned(),
        "texts.json".to_owned(),
        "--matched-plan".to_owned(),
        "matched_plan.json".to_owned(),
        "--matched".to_owned(),
        "matched.json".to_owned(),
    ];
    let outcome = run_with_transport(&args, &MemoryTransport::new(files));
    let parsed = if outcome.exit_code < 2 {
        Ok(serde_json::from_str(&outcome.stdout)?)
    } else {
        Err(outcome.stderr.trim_end().to_owned())
    };
    Ok((outcome.exit_code, parsed))
}

fn run(b: &Bundle) -> TestResult<(i32, Result<Value, String>)> {
    run_placebo(b, None, None)
}

/// The error text of a refused run, failing the test when it passed.
fn refused(value: Result<Value, String>) -> TestResult<String> {
    match value {
        Ok(_) => Err(failure("expected a refusal")),
        Err(error) => Ok(error),
    }
}

fn report(b: &Bundle) -> TestResult<Value> {
    let (code, value) = run(b)?;
    assert_eq!(code, 0, "the placebo panel must pass: {value:?}");
    value.map_err(failure)
}

#[test]
fn content_beats_all_three_controls() -> TestResult {
    let got = report(&default_bundle()?)?;
    assert_eq!(got["decision"], json!("content_supported"));
    assert_eq!(got["reasons"], json!([]));
    assert_eq!(
        got["against"]["unrelated"],
        json!({"gain_points": 100.0, "p_value": 1.0 / 64.0, "shown": true})
    );
    let mut requests = Map::new();
    for arm in ARMS {
        requests.insert(arm.to_owned(), json!(120));
    }
    assert_eq!(got["requests"], Value::Object(requests));
    Ok(())
}

#[test]
fn a_control_that_explains_the_gain_holds() -> TestResult {
    for arm in ["unrelated", "reminder", "absent"] {
        for done in [2_u64, 6] {
            let mut counts = good();
            counts.insert(arm, done);
            let b = bundle(&counts, 6, 2)?;
            let (code, value) = run(&b)?;
            let got = value.map_err(failure)?;
            assert_eq!(code, 1, "{arm} completed {done}");
            assert_eq!(got["decision"], json!("hold"), "{arm} completed {done}");
            assert_eq!(
                got["reasons"],
                json!([format!("gain over {arm} not shown")]),
                "{arm} completed {done}"
            );
        }
    }
    Ok(())
}

#[test]
fn significant_but_small_gain_holds() -> TestResult {
    let counts = BTreeMap::from([
        ("learned", 6_u64),
        ("unrelated", 0),
        ("reminder", 0),
        ("absent", 0),
    ]);
    let mut b = bundle(&counts, 60, 2)?;
    let got = report(&b)?;
    assert_eq!(got["against"]["absent"]["gain_points"], json!(10.0));
    b = bundle(&counts, 60, 2)?;
    put(&mut b.plan, "/min_gain_points", json!(11))?;
    let (code, value) = run(&b)?;
    let got = value.map_err(failure)?;
    assert_eq!(code, 1);
    let expected: Vec<Value> = ARMS[1..]
        .iter()
        .map(|arm| json!(format!("gain over {arm} not shown")))
        .collect();
    assert_eq!(got["reasons"], Value::Array(expected));
    Ok(())
}

#[test]
fn more_tasks_in_one_family_are_not_more_evidence() -> TestResult {
    let mut b = default_bundle()?;
    let moved = b
        .plan
        .pointer("/families/f5/t5")
        .cloned()
        .ok_or_else(|| failure("missing t5"))?;
    drop_path(&mut b.plan, "/families/f5")?;
    put(&mut b.plan, "/families/f0/t5", moved)?;
    let got = report(&b)?;
    assert_eq!(got["families"], json!(5));
    assert_eq!(got["against"]["absent"]["p_value"], json!(1.0 / 32.0));
    Ok(())
}

#[test]
fn a_repeat_counts_only_when_all_variants_pass() -> TestResult {
    let mut b = default_bundle()?;
    for row in rows_mut(&mut b.results)? {
        if row.get("arm").and_then(Value::as_str) == Some("learned")
            && row.get("variant").and_then(Value::as_str) == Some("new")
            && row.get("repeat").and_then(Value::as_i64) == Some(0)
        {
            put(row, "/attempts/0/passed", json!(false))?;
        }
    }
    let (_, value) = run(&b)?;
    let got = value.map_err(failure)?;
    assert_eq!(got["against"]["absent"]["gain_points"], json!(50.0));
    Ok(())
}

#[test]
fn matched_hold_still_stands() -> TestResult {
    let mut b = default_bundle()?;
    put(&mut b.gate, "/status", json!("not_improved"))?;
    let (code, value) = run(&b)?;
    let got = value.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["reasons"], json!(["matched baselines: hold"]));
    let row = rows_mut(&mut b.results)?
        .first_mut()
        .ok_or_else(|| failure("missing row"))?;
    put(row, "/attempts/0/passed", Value::Null)?;
    let (_, value) = run(&b)?;
    let got = value.map_err(failure)?;
    assert_eq!(got["decision"], json!("hold"));
    Ok(())
}

/// Put an unscored attempt before the recorded one.
#[allow(clippy::needless_pass_by_value)]
fn retry(b: &mut Bundle, arm: &str, count: usize, passed: Option<Value>) -> TestResult {
    let mut inserted = 0_usize;
    for row in rows_mut(&mut b.results)? {
        if inserted >= count {
            break;
        }
        let is_target = row.get("arm").and_then(Value::as_str) == Some(arm)
            && row.get("variant").and_then(Value::as_str) == Some("new")
            && row.get("repeat").and_then(Value::as_i64) == Some(0);
        if !is_target {
            continue;
        }
        let attempts = array_mut(field_mut(row, "attempts")?)?;
        let first = attempts
            .first()
            .cloned()
            .ok_or_else(|| failure("missing attempt"))?;
        let mut lost = first;
        let lost_run = format!(
            "{}-lost",
            lost.get("run").and_then(Value::as_str).unwrap_or_default()
        );
        put(&mut lost, "/run", json!(lost_run))?;
        let passed = passed.clone().unwrap_or(Value::Null);
        put(&mut lost, "/passed", passed)?;
        attempts.insert(0, lost);
        inserted += 1;
    }
    Ok(())
}

#[test]
fn retries_are_counted_against_the_learned_text() -> TestResult {
    let mut b = bundle(&good(), 6, 4)?;
    retry(&mut b, "learned", 1, None)?;
    let (code, value) = run(&b)?;
    let got = value.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["retried_rows"]["learned"], json!(1));
    assert_eq!(got["requests"]["learned"], json!(245));

    let mut b = bundle(&good(), 6, 1)?;
    retry(&mut b, "learned", 6, None)?;
    let (code, value) = run(&b)?;
    let got = value.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("unknown"));
    let expected: Vec<Value> = ARMS[1..]
        .iter()
        .map(|arm| json!(format!("gain over {arm} depends on retried rows")))
        .collect();
    assert_eq!(got["reasons"], Value::Array(expected));

    let mut b = bundle(&good(), 6, 1)?;
    retry(&mut b, "unrelated", 6, None)?;
    let (code, value) = run(&b)?;
    let got = value.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(
        got["reasons"],
        json!(["gain over unrelated depends on retried rows"])
    );
    Ok(())
}

#[test]
fn unscored_row_is_unknown() -> TestResult {
    for arm in ARMS {
        let mut b = default_bundle()?;
        let row = row_for_arm_mut(&mut b.results, arm)?;
        put(row, "/attempts/0/passed", Value::Null)?;
        let (code, value) = run(&b)?;
        let got = value.map_err(failure)?;
        assert_eq!(code, 1, "{arm}");
        assert_eq!(got["decision"], json!("unknown"), "{arm}");
        assert_eq!(got["unscored_rows"][arm], json!(1), "{arm}");
    }
    Ok(())
}

/// Replace one arm's text everywhere the plan and rows name it.
fn set_text(b: &mut Bundle, arm: &str, value: &str) -> TestResult {
    let digest = digest(value);
    put(&mut b.texts, &format!("/{arm}"), json!(value))?;
    put(&mut b.plan, &format!("/arms/{arm}"), json!(digest.clone()))?;
    for row in rows_mut(&mut b.results)? {
        if row.get("arm").and_then(Value::as_str) == Some(arm) {
            put(row, "/attempts/0/loaded", json!([digest.clone()]))?;
        }
    }
    Ok(())
}

/// Change fields of the first attempt of one arm's first row.
fn edit_attempt(b: &mut Bundle, arm: &str, change: &[(&str, Value)]) -> TestResult {
    let row = row_for_arm_mut(&mut b.results, arm)?;
    for (field, value) in change {
        put(row, &format!("/attempts/0/{field}"), value.clone())?;
    }
    Ok(())
}

/// Apply plan field changes.
fn edit_plan(b: &mut Bundle, change: &[(&str, Value)]) -> TestResult {
    for (field, value) in change {
        put(&mut b.plan, &format!("/{field}"), value.clone())?;
    }
    Ok(())
}

/// Rename one placebo task to a matched task name everywhere.
fn reuse_one_task(b: &mut Bundle) -> TestResult {
    let variants = b
        .plan
        .pointer("/families/f0/t0")
        .cloned()
        .ok_or_else(|| failure("missing t0"))?;
    drop_path(&mut b.plan, "/families/f0/t0")?;
    put(&mut b.plan, "/families/f0/prior-t0", variants)?;
    for row in rows_mut(&mut b.results)? {
        if row.get("task").and_then(Value::as_str) == Some("t0") {
            put(row, "/task", json!("prior-t0"))?;
        }
    }
    Ok(())
}

/// Every refusal, as (label, expected fragment).
fn faults() -> Vec<(&'static str, &'static str)> {
    vec![
        ("matched task replayed", "fresh tasks"),
        ("matched panel renamed", "fresh tasks"),
        (
            "learned skill left in the no-skill home",
            "loaded other skills",
        ),
        (
            "learned skill beside the unrelated one",
            "loaded other skills",
        ),
        ("learned skill never loaded", "loaded other skills"),
        ("arm started from another home", "another state"),
        ("key term in unrelated text", "contains a key term"),
        ("unrelated text copies the lesson", "copies the learned"),
        ("unrelated text too short", "within 2%"),
        ("unrelated text padded with spaces", "within 2%"),
        ("reminder over a quarter of the lesson", "one line"),
        ("reminder on two lines", "one line"),
        ("reminder over 30 words", "one line"),
        ("reminder names no key term", "must name a key term"),
        ("key term absent from the lesson", "must occur"),
        ("no key terms", "key terms"),
        ("scored family used for learning", "used for learning"),
        ("text changed after planning", "not the planned one"),
        ("two arms share a text", "texts must differ"),
        ("one run scored twice", "reused"),
        ("other settings", "other model settings"),
        ("over the request budget", "request budget"),
        ("scored without a request", "request budget"),
        ("boolean request count", "request budget"),
        (
            "failure retried until it passed",
            "scored attempt was retried",
        ),
        ("extra attempt for one arm", "attempt limit"),
        ("no attempt", "attempt limit"),
        ("dropped row", "exactly the planned runs"),
        ("extra repeat for one arm", "exactly the planned runs"),
        ("score as a number", "true, false or null"),
        ("four families", "fewer than five"),
        ("task in two families", "distinct"),
        ("other task set", "another task set"),
        ("matched report on another grader", "another grader"),
        ("fourth text", "exactly the three skills"),
        ("text not stripped", "stripped body"),
        ("extra plan field", "plan has missing"),
        ("malformed digest", "needs its digests"),
        ("absent arm names a skill", "no skill for absent"),
        ("unnamed family", "named task families"),
        ("empty family", "needs named tasks"),
        ("learning families not stated", "families learned from"),
        ("zero minimum gain", "out of range"),
        ("extra result field", "results have missing"),
        ("extra row field", "row has missing"),
        ("extra attempt field", "attempt has missing"),
        ("repeat as true", "unnamed"),
        ("row counted twice", "row is repeated"),
        (
            "matched report pinned to another file",
            "matched report digest",
        ),
    ]
}

fn apply_fault(b: &mut Bundle, label: &str) -> TestResult {
    let learned_words: Vec<&str> = LEARNED.split_whitespace().collect();
    let unrelated_words: Vec<&str> = UNRELATED.split_whitespace().collect();
    let copied = learned_words[6..16].join(" ");
    let repeated = format!("{REMINDER}{}", " now".repeat(26));
    let quadruple = |text: &str| format!("{text} {text} {text} {text}");
    match label {
        "matched task replayed" => reuse_one_task(b)?,
        "matched panel renamed" => {
            edit_plan(b, &[("tasks_sha256", json!("8".repeat(64)))])?;
            put(&mut b.results, "/tasks_sha256", json!("8".repeat(64)))?;
        }
        "learned skill left in the no-skill home" => {
            let learned = digest(LEARNED);
            edit_attempt(b, "absent", &[("loaded", json!([learned]))])?;
        }
        "learned skill beside the unrelated one" => {
            let unrelated = digest(UNRELATED);
            let learned = digest(LEARNED);
            edit_attempt(b, "unrelated", &[("loaded", json!([unrelated, learned]))])?;
        }
        "learned skill never loaded" => edit_attempt(b, "learned", &[("loaded", json!([]))])?,
        "arm started from another home" => {
            edit_attempt(b, "absent", &[("base_sha256", json!("4".repeat(64)))])?;
        }
        "key term in unrelated text" => {
            set_text(b, "unrelated", &UNRELATED.replace("container", "changelog"))?;
        }
        "unrelated text copies the lesson" => {
            let tail = unrelated_words[10..]
                .join(" ")
                .replace("monthly", "every-fortnight");
            set_text(b, "unrelated", &format!("{copied} {tail}"))?;
        }
        "unrelated text too short" => {
            set_text(b, "unrelated", &UNRELATED.replace("container", "pot"))?;
        }
        "unrelated text padded with spaces" => {
            let head = unrelated_words[..20].join(" ");
            let pad = " ".repeat(187usize.saturating_sub(head.len()));
            set_text(b, "unrelated", &format!("{head}{pad}leaves."))?;
        }
        "reminder over a quarter of the lesson" => {
            set_text(b, "reminder", &format!("{REMINDER} It has the rules."))?;
        }
        "reminder on two lines" => {
            set_text(b, "reminder", "Read CONTRIBUTING.md\nfirst.")?;
        }
        "reminder over 30 words" => {
            set_text(b, "learned", &quadruple(LEARNED))?;
            set_text(b, "unrelated", &quadruple(UNRELATED))?;
            set_text(b, "reminder", &repeated)?;
        }
        "reminder names no key term" => {
            set_text(b, "reminder", "Follow the project rules.")?;
        }
        "key term absent from the lesson" => {
            edit_plan(b, &[("terms", json!(["CONTRIBUTING.md", "pytest"]))])?;
        }
        "no key terms" => edit_plan(b, &[("terms", json!([]))])?,
        "scored family used for learning" => {
            edit_plan(b, &[("learned_from", json!(["seen", "f2"]))])?;
        }
        "text changed after planning" => {
            put(&mut b.texts, "/unrelated", json!(format!("{UNRELATED}.")))?;
        }
        "two arms share a text" => {
            put(&mut b.plan, "/arms/unrelated", json!(digest(LEARNED)))?;
        }
        "one run scored twice" => {
            edit_attempt(b, "absent", &[("run", json!("learned-0-old-0"))])?;
        }
        "other settings" => {
            edit_attempt(b, "absent", &[("settings_sha256", json!("4".repeat(64)))])?;
        }
        "over the request budget" => {
            edit_attempt(b, "learned", &[("requests", json!(21))])?;
        }
        "scored without a request" => {
            edit_attempt(b, "learned", &[("requests", json!(0))])?;
        }
        "boolean request count" => {
            edit_attempt(b, "learned", &[("requests", json!(true))])?;
        }
        "failure retried until it passed" => {
            retry(b, "learned", 1, Some(json!(false)))?;
        }
        "extra attempt for one arm" => {
            retry(b, "learned", 1, None)?;
            retry(b, "learned", 1, None)?;
        }
        "no attempt" => {
            let row = rows_mut(&mut b.results)?
                .first_mut()
                .ok_or_else(|| failure("missing row"))?;
            put(row, "/attempts", json!([]))?;
        }
        "dropped row" => {
            rows_mut(&mut b.results)?
                .pop()
                .ok_or_else(|| failure("missing row"))?;
        }
        "extra repeat for one arm" => {
            let row = rows_mut(&mut b.results)?
                .first_mut()
                .ok_or_else(|| failure("missing row"))?;
            put(row, "/repeat", json!(2))?;
        }
        "score as a number" => edit_attempt(b, "absent", &[("passed", json!(1))])?,
        "four families" => {
            drop_path(&mut b.plan, "/families/f0")?;
            drop_path(&mut b.plan, "/families/f1")?;
        }
        "task in two families" => {
            put(&mut b.plan, "/families/f0/t1", json!(["old", "new"]))?;
        }
        "other task set" => {
            put(&mut b.results, "/tasks_sha256", json!("4".repeat(64)))?;
        }
        "matched report on another grader" => {
            edit_plan(b, &[("grader_sha256", json!("4".repeat(64)))])?;
        }
        "fourth text" => {
            put(&mut b.texts, "/extra", json!("x"))?;
        }
        "text not stripped" => {
            set_text(b, "unrelated", &format!("{UNRELATED} "))?;
        }
        "extra plan field" => edit_plan(b, &[("note", json!("x"))])?,
        "malformed digest" => edit_plan(b, &[("base_sha256", json!("E".repeat(64)))])?,
        "absent arm names a skill" => {
            put(&mut b.plan, "/arms/absent", json!("4".repeat(64)))?;
        }
        "unnamed family" => {
            put(&mut b.plan, "/families/ ", json!({"t9": ["old"]}))?;
        }
        "empty family" => {
            put(&mut b.plan, "/families/f9", json!({}))?;
        }
        "learning families not stated" => edit_plan(b, &[("learned_from", json!([]))])?,
        "zero minimum gain" => edit_plan(b, &[("min_gain_points", json!(0))])?,
        "extra result field" => {
            put(&mut b.results, "/note", json!("x"))?;
        }
        "extra row field" => {
            let row = rows_mut(&mut b.results)?
                .first_mut()
                .ok_or_else(|| failure("missing row"))?;
            put(row, "/note", json!("x"))?;
        }
        "extra attempt field" => edit_attempt(b, "absent", &[("note", json!("x"))])?,
        "repeat as true" => {
            for row in rows_mut(&mut b.results)? {
                if row.get("repeat").and_then(Value::as_i64) == Some(1) {
                    put(row, "/repeat", json!(true))?;
                    break;
                }
            }
        }
        "row counted twice" => {
            let rows = rows_mut(&mut b.results)?;
            let mut last = rows
                .first()
                .cloned()
                .ok_or_else(|| failure("missing row"))?;
            put(
                &mut last,
                "/attempts",
                json!([{"run": "second", "loaded": [digest(LEARNED)], "base_sha256": "e".repeat(64), "settings_sha256": "c".repeat(64), "requests": 5, "passed": true}]),
            )?;
            rows.push(last);
        }
        "matched report pinned to another file" => {
            edit_plan(b, &[("matched_sha256", json!("4".repeat(64)))])?;
        }
        _ => return Err(failure(format!("unknown fault {label}"))),
    }
    Ok(())
}

#[test]
fn faulty_evidence_is_refused() -> TestResult {
    for (label, why) in faults() {
        let mut b = default_bundle()?;
        apply_fault(&mut b, label)?;
        let (code, value) = run(&b)?;
        assert_eq!(code, 2, "{label}: {value:?}");
        let error = refused(value)?;
        assert!(
            error.contains(why),
            "{label}: {error} does not contain {why}"
        );
    }
    Ok(())
}

#[test]
fn matched_report_must_be_about_this_skill_and_plan() -> TestResult {
    let mut b = default_bundle()?;
    set_text(&mut b, "learned", &LEARNED.replace("seventy", "eighty"))?;
    let (code, value) = run(&b)?;
    assert_eq!(code, 2);
    let error = refused(value)?;
    assert!(error.contains("another skill"), "{error}");

    let b = default_bundle()?;
    let (code, value) = run_placebo(&b, None, Some(&json!({"plan_sha256": "4".repeat(64)})))?;
    assert_eq!(code, 2);
    let error = refused(value)?;
    assert!(error.contains("another plan"), "{error}");

    let b = default_bundle()?;
    let (code, value) = run_placebo(&b, None, Some(&json!({"decision": "maybe"})))?;
    assert_eq!(code, 2);
    let error = refused(value)?;
    assert!(error.contains("no decision"), "{error}");
    Ok(())
}

#[test]
fn plan_is_pinned() -> TestResult {
    let b = default_bundle()?;
    let (code, value) = run_placebo(&b, Some(&"0".repeat(64)), None)?;
    assert_eq!(code, 2);
    let error = refused(value)?;
    assert!(error.contains("plan digest"), "{error}");
    Ok(())
}

#[test]
fn plans_without_the_ledger_key_are_unchanged() -> TestResult {
    let mut b = default_bundle()?;
    assert_eq!(run(&b)?.0, 0);
    let row = rows_mut(&mut b.results)?
        .first_mut()
        .ok_or_else(|| failure("missing row"))?;
    let attempts = array_mut(field_mut(row, "attempts")?)?;
    attempts.insert(0, json!({"run": "lost", "passed": null}));
    let (code, value) = run(&b)?;
    assert_eq!(code, 2);
    let error = refused(value)?;
    assert!(error.contains("missing or extra fields"), "{error}");
    put(&mut b.plan, "/attempt_ledger", json!(false))?;
    let (code, value) = run(&b)?;
    assert_eq!(code, 2);
    let error = refused(value)?;
    assert!(error.contains("must be true or left out"), "{error}");
    Ok(())
}
