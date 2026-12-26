//! Library and command contracts for matched-baseline skill comparison.

#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_gates::{ArtifactType, ConstraintValidator};
use hermes_evolve_pipeline::RunStatus;
use hermes_evolve_verification::cli::{CliOutcome, CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::{ARMS, beyond_noise, grouped};
use hermes_evolve_verification::skill_gate_report::{ALPHA, CONSTRAINTS, REFUSED};
use hermes_evolve_verification::util::rational_to_f64;
use num_bigint::BigInt;
use num_rational::BigRational;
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

fn rows_mut(results: &mut Value) -> TestResult<&mut Vec<Value>> {
    array_mut(field_mut(results, "rows")?)
}

fn last_row_mut(results: &mut Value) -> TestResult<&mut Value> {
    rows_mut(results)?
        .last_mut()
        .ok_or_else(|| failure("missing last row"))
}

fn row_for_arm_mut<'a>(results: &'a mut Value, arm: &str) -> TestResult<&'a mut Value> {
    rows_mut(results)?
        .iter_mut()
        .find(|row| row.get("arm").and_then(Value::as_str) == Some(arm))
        .ok_or_else(|| failure(format!("missing row for {arm}")))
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
    if let Ok(index) = last.parse::<usize>() {
        if let Some(array) = parent.as_array_mut()
            && index < array.len()
        {
            array.remove(index);
            return Ok(());
        }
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

const WIN: Done = Done {
    candidate: 5,
    current: 1,
    absent: 4,
    handwritten: 4,
};

fn skills() -> Value {
    json!({
        "candidate": "1".repeat(64),
        "current": "2".repeat(64),
        "absent": null,
        "handwritten": "3".repeat(64),
    })
}

/// The fields a successful run writes for a protected win: 5 of 5 changed rows improve, p = 1/32.
fn report() -> Value {
    let before = [vec![1.0; 5], vec![0.0; 5]].concat();
    let after = vec![1.0; 10];
    let mut names = CONSTRAINTS.to_vec();
    names.sort_unstable();
    let constraints = names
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

/// `done`: whole scenarios completed per arm. Unfinished ones still pass their first variant.
fn panel(done: Done, n: usize) -> TestResult<(Value, Value, Value)> {
    let mut scenarios = Map::new();
    for index in 0..n {
        scenarios.insert(format!("t{index}"), json!(["old", "new"]));
    }
    let arms = skills();
    let mut rows = Vec::new();
    for arm in ARMS {
        let artifact = arms
            .get(arm)
            .cloned()
            .ok_or_else(|| failure("missing arm artifact"))?;
        let complete = done.get(arm).ok_or_else(|| failure("missing arm count"))?;
        for index in 0..n {
            let index = u64::try_from(index)?;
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
    Ok((plan, results, report()))
}

fn invoke(
    plan: &Value,
    results: &Value,
    gate: &Value,
    results_raw: Option<&str>,
    pin: Option<&str>,
    number: Option<&str>,
) -> TestResult<(i32, Option<Value>)> {
    let mut gate_raw = serde_json::to_string(gate)?;
    gate_raw = gate_raw.replace("\"NUMBER\"", number.unwrap_or("null"));
    let gate_sha256 = sha256(gate_raw.as_bytes());
    let mut plan_value = plan.clone();
    if let Some(object) = plan_value.as_object_mut()
        && !object.contains_key("gate_sha256")
    {
        object.insert("gate_sha256".to_owned(), Value::String(gate_sha256));
    }
    let plan_raw = serde_json::to_string(&plan_value)?;
    let results_raw = match results_raw {
        Some(text) => text.to_owned(),
        None => serde_json::to_string(results)?,
    };
    let pin = pin.map_or_else(|| sha256(plan_raw.as_bytes()), ToOwned::to_owned);
    let files = BTreeMap::from([
        ("plan.json".to_owned(), plan_raw.into_bytes()),
        ("results.json".to_owned(), results_raw.into_bytes()),
        ("gate.json".to_owned(), gate_raw.into_bytes()),
    ]);
    let args = vec![
        "matched-baselines".to_owned(),
        "results.json".to_owned(),
        "--plan".to_owned(),
        "plan.json".to_owned(),
        "--plan-sha256".to_owned(),
        pin,
        "--gate".to_owned(),
        "gate.json".to_owned(),
    ];
    let outcome = run_with_transport(&args, &MemoryTransport::new(files));
    let parsed = if outcome.exit_code < 2 {
        Some(serde_json::from_str(&outcome.stdout)?)
    } else {
        None
    };
    Ok((outcome.exit_code, parsed))
}

fn run(plan: &Value, results: &Value, gate: &Value) -> TestResult<(i32, Option<Value>)> {
    invoke(plan, results, gate, None, None, None)
}

fn output(outcome: (i32, Option<Value>)) -> TestResult<(i32, Value)> {
    let (code, value) = outcome;
    let value = value.ok_or_else(|| failure("missing report"))?;
    Ok((code, value))
}

#[test]
fn clears_only_above_every_arm() -> TestResult {
    let (plan, results, gate) = panel(WIN, 6)?;
    let (code, got) = output(run(&plan, &results, &gate)?)?;
    assert_eq!(code, 0);
    assert_eq!(got["decision"], json!("clears"));
    assert_eq!(
        got["complete"],
        json!({"candidate": 5, "current": 1, "absent": 4, "handwritten": 4})
    );
    assert_eq!(got["reasons"], json!([]));
    assert_eq!(
        got["against"]["absent"],
        json!({"gained": ["t4"], "lost": []})
    );
    assert_eq!(
        got["plan_sha256"].as_str().map(str::len),
        Some(64),
        "report carries the pinned plan digest"
    );
    Ok(())
}

#[test]
fn tie_or_loss_to_any_arm_holds() -> TestResult {
    for arm in ["current", "absent", "handwritten"] {
        for score in [5_u64, 6] {
            let mut done = WIN;
            match arm {
                "current" => done.current = score,
                "absent" => done.absent = score,
                "handwritten" => done.handwritten = score,
                _ => return Err(failure("unknown arm")),
            }
            let (plan, results, gate) = panel(done, 6)?;
            let (code, got) = output(run(&plan, &results, &gate)?)?;
            assert_eq!(code, 1, "{arm} scored {score}");
            assert_eq!(got["decision"], json!("hold"), "{arm} scored {score}");
            assert_eq!(
                got["reasons"],
                json!([format!("does not complete more scenarios than {arm}")]),
                "{arm} scored {score}"
            );
        }
    }
    Ok(())
}

#[test]
fn more_rows_cannot_replace_whole_scenarios() -> TestResult {
    let (plan, mut results, gate) = panel(
        Done {
            candidate: 2,
            current: 2,
            absent: 0,
            handwritten: 0,
        },
        6,
    )?;
    for row in rows_mut(&mut results)? {
        let arm = row.get("arm").and_then(Value::as_str);
        let task = row.get("task").and_then(Value::as_str);
        if arm == Some("current") && task != Some("t0") && task != Some("t1") {
            put(row, "/passed", json!(false))?;
        }
    }
    let (code, got) = output(run(&plan, &results, &gate)?)?;
    assert_eq!(code, 1);
    assert_eq!(
        got["reasons"],
        json!(["does not complete more scenarios than current"])
    );
    Ok(())
}

#[test]
fn recorded_refusals_survive_a_clean_win() -> TestResult {
    let mut statuses = REFUSED.to_vec();
    statuses.sort_unstable();
    for status in statuses {
        let (plan, results, mut gate) = panel(WIN, 6)?;
        put(&mut gate, "/status", json!(status))?;
        let (code, got) = output(run(&plan, &results, &gate)?)?;
        assert_eq!(code, 1, "{status}");
        assert_eq!(got["decision"], json!("hold"), "{status}");
        assert_eq!(
            got["reasons"],
            json!([format!("existing gate: {status}")]),
            "{status}"
        );
        let mut results = results;
        let row = rows_mut(&mut results)?
            .first_mut()
            .ok_or_else(|| failure("missing row"))?;
        put(row, "/passed", Value::Null)?;
        let (_, got) = output(run(&plan, &results, &gate)?)?;
        assert_eq!(
            got["decision"],
            json!("hold"),
            "{status} with an unscored row"
        );
    }
    Ok(())
}

#[test]
fn run_stopped_before_a_candidate_is_still_a_refusal() -> TestResult {
    let (plan, results, gate) = panel(WIN, 6)?;
    let mut stopped = gate.clone();
    drop_path(&mut stopped, "/baseline_sha256")?;
    drop_path(&mut stopped, "/evolved_sha256")?;
    put(&mut stopped, "/status", json!("budget_exhausted"))?;
    let (_, got) = output(run(&plan, &results, &stopped)?)?;
    assert_eq!(got["reasons"], json!(["existing gate: budget_exhausted"]));

    let mut not_improved = stopped.clone();
    put(&mut not_improved, "/status", json!("not_improved"))?;
    assert_eq!(run(&plan, &results, &not_improved)?.0, 2);

    let mut partial = stopped;
    put(&mut partial, "/evolved_sha256", json!("4".repeat(64)))?;
    assert_eq!(run(&plan, &results, &partial)?.0, 2);
    Ok(())
}

#[test]
fn unscored_row_is_unknown_not_a_failure() -> TestResult {
    for arm in ARMS {
        let (plan, mut results, gate) = panel(WIN, 6)?;
        let row = row_for_arm_mut(&mut results, arm)?;
        put(row, "/passed", Value::Null)?;
        let (code, got) = output(run(&plan, &results, &gate)?)?;
        assert_eq!(code, 1, "{arm}");
        assert_eq!(got["decision"], json!("unknown"), "{arm}");
        assert_eq!(got["complete"], Value::Null, "{arm}");
        assert_eq!(got["unscored_rows"][arm], json!(1), "{arm}");
    }
    Ok(())
}

#[test]
fn uneven_variants_and_any_row_order() -> TestResult {
    let (mut plan, mut results, gate) = panel(WIN, 6)?;
    put(&mut plan, "/scenarios/t0", json!(["old"]))?;
    let rows = rows_mut(&mut results)?;
    rows.retain(|row| {
        !(row.get("task").and_then(Value::as_str) == Some("t0")
            && row.get("variant").and_then(Value::as_str) == Some("new"))
    });
    rows.reverse();
    assert_eq!(run(&plan, &results, &gate)?.0, 0);
    Ok(())
}

fn refused_evidence(
    label: &str,
    edit: impl FnOnce(&mut Value, &mut Value, &mut Value) -> TestResult,
) -> TestResult {
    let (mut plan, mut results, mut gate) = panel(WIN, 6)?;
    edit(&mut plan, &mut results, &mut gate)?;
    let (code, _) = run(&plan, &results, &gate)?;
    assert_eq!(code, 2, "{label}");
    Ok(())
}

#[test]
fn mismatched_evidence_is_refused() -> TestResult {
    refused_evidence("dropped row", |_, results, _| {
        rows_mut(results)?
            .pop()
            .ok_or_else(|| failure("missing row"))?;
        Ok(())
    })?;
    refused_evidence("absent arm removed", |_, results, _| {
        rows_mut(results)?.retain(|row| row.get("arm").and_then(Value::as_str) != Some("absent"));
        Ok(())
    })?;
    refused_evidence("last task removed", |_, results, _| {
        rows_mut(results)?.retain(|row| row.get("task").and_then(Value::as_str) != Some("t5"));
        Ok(())
    })?;
    refused_evidence("repeated row", |_, results, _| {
        let rows = rows_mut(results)?;
        let last = rows.last().cloned().ok_or_else(|| failure("missing row"))?;
        rows.push(last);
        Ok(())
    })?;
    refused_evidence("same cell with another verdict", |_, results, _| {
        let rows = rows_mut(results)?;
        let mut last = rows.last().cloned().ok_or_else(|| failure("missing row"))?;
        put(&mut last, "/passed", json!(true))?;
        rows.push(last);
        Ok(())
    })?;
    refused_evidence("extra task", |_, results, _| {
        let rows = rows_mut(results)?;
        let mut last = rows.last().cloned().ok_or_else(|| failure("missing row"))?;
        put(&mut last, "/task", json!("t9"))?;
        rows.push(last);
        Ok(())
    })?;
    refused_evidence("extra variant", |p, _, _| {
        let variants = array_mut(
            field_mut(p, "scenarios")?
                .get_mut("t5")
                .ok_or_else(|| failure("missing t5"))?,
        )?;
        variants.push(json!("third"));
        Ok(())
    })?;
    refused_evidence("unknown variant", |_, results, _| {
        put(last_row_mut(results)?, "/variant", json!("other"))
    })?;
    refused_evidence("unknown arm", |_, results, _| {
        put(last_row_mut(results)?, "/arm", json!("neutral"))
    })?;
    refused_evidence("arm is not text", |_, results, _| {
        put(last_row_mut(results)?, "/arm", json!(["absent"]))
    })?;
    refused_evidence("integer pass", |_, results, _| {
        put(last_row_mut(results)?, "/passed", json!(1))
    })?;
    refused_evidence("text pass", |_, results, _| {
        put(last_row_mut(results)?, "/passed", json!("true"))
    })?;
    refused_evidence("artifact changed", |_, results, _| {
        put(
            last_row_mut(results)?,
            "/artifact_sha256",
            json!("4".repeat(64)),
        )
    })?;
    refused_evidence("settings changed", |_, results, _| {
        put(
            last_row_mut(results)?,
            "/settings_sha256",
            json!("4".repeat(64)),
        )
    })?;
    refused_evidence("extra row field", |_, results, _| {
        put(last_row_mut(results)?, "/note", json!("x"))
    })?;
    refused_evidence("absent row names a skill", |_, results, _| {
        let row = row_for_arm_mut(results, "absent")?;
        put(row, "/artifact_sha256", json!(sha256(b"")))
    })?;
    refused_evidence("another task set", |_, results, _| {
        put(results, "/tasks_sha256", json!("4".repeat(64)))
    })?;
    refused_evidence("another grader", |_, results, _| {
        put(results, "/grader_sha256", json!("4".repeat(64)))
    })?;
    refused_evidence("rows object", |_, results, _| {
        put(results, "/rows", json!({}))
    })?;
    refused_evidence("rows dropped", |_, results, _| drop_path(results, "/rows"))?;
    refused_evidence("handwritten arm dropped", |plan, _, _| {
        object_mut(field_mut(plan, "arms")?)?.remove("handwritten");
        Ok(())
    })?;
    refused_evidence("absent arm names a skill", |plan, _, _| {
        put(plan, "/arms/absent", json!("4".repeat(64)))
    })?;
    refused_evidence("empty plan", |plan, _, _| {
        put(plan, "/scenarios", json!({}))
    })?;
    refused_evidence("empty variants", |plan, _, _| {
        put(plan, "/scenarios/t5", json!([]))
    })?;
    refused_evidence("repeated variant", |plan, _, _| {
        put(plan, "/scenarios/t5", json!(["old", "new", "new"]))
    })?;
    refused_evidence("settings digest missing", |plan, _, _| {
        put(plan, "/settings_sha256", Value::Null)
    })?;
    refused_evidence("gate digest changed", |plan, _, _| {
        put(plan, "/gate_sha256", json!("4".repeat(64)))
    })?;
    refused_evidence("extra plan field", |plan, _, _| {
        put(plan, "/extra", json!(1))
    })?;
    refused_evidence("candidate changed", |_, _, gate| {
        put(gate, "/evolved_sha256", json!("4".repeat(64)))
    })?;
    refused_evidence("baseline changed", |_, _, gate| {
        put(gate, "/baseline_sha256", json!("4".repeat(64)))
    })?;
    refused_evidence("status dropped", |_, _, gate| drop_path(gate, "/status"))?;
    Ok(())
}

#[test]
fn handwritten_arm_cannot_be_a_copy_or_empty() -> TestResult {
    for text in ["2".repeat(64), sha256(b"")] {
        let (mut plan, mut results, gate) = panel(WIN, 6)?;
        put(&mut plan, "/arms/handwritten", json!(text.clone()))?;
        let row = row_for_arm_mut(&mut results, "handwritten")?;
        put(row, "/artifact_sha256", json!(text))?;
        assert_eq!(run(&plan, &results, &gate)?.0, 2);
    }
    Ok(())
}

#[test]
fn absent_arm_cannot_name_a_skill() -> TestResult {
    let (mut plan, mut results, gate) = panel(WIN, 6)?;
    put(&mut plan, "/arms/absent", json!("4".repeat(64)))?;
    let row = row_for_arm_mut(&mut results, "absent")?;
    put(row, "/artifact_sha256", json!("4".repeat(64)))?;
    assert_eq!(run(&plan, &results, &gate)?.0, 2);
    Ok(())
}

#[test]
fn pinned_plan_and_plain_json() -> TestResult {
    let (plan, results, gate) = panel(WIN, 6)?;
    let zero = "0".repeat(64);
    assert_eq!(
        invoke(&plan, &results, &gate, None, Some(zero.as_str()), None)?.0,
        2
    );
    assert_eq!(invoke(&json!([]), &results, &gate, None, None, None)?.0, 2);
    assert_eq!(invoke(&plan, &results, &json!([]), None, None, None)?.0, 2);
    let text = serde_json::to_string(&results)?;
    let body = text
        .strip_suffix('}')
        .ok_or_else(|| failure("results is not an object"))?;
    let duplicate = format!("{body}, \"rows\": []}}");
    assert_eq!(
        invoke(&plan, &results, &gate, Some(&duplicate), None, None)?.0,
        2
    );
    let deep = "[".repeat(200_000);
    assert_eq!(
        invoke(&plan, &results, &gate, Some(&deep), None, None)?.0,
        2
    );
    Ok(())
}

fn swap(gate: &mut Value) -> TestResult {
    let scores = json!([vec![1.0; 4], vec![0.0], vec![1.0; 5]].concat());
    put(gate, "/evolved_scores", scores.clone())?;
    put(gate, "/evolved_unit_scores", scores)?;
    put(gate, "/judge_unit_ratios/evolved/4", json!("0"))?;
    put(gate, "/evolved_score", json!(0.9))?;
    put(gate, "/improvement", json!(0.4))
}

fn weak(gate: &mut Value) -> TestResult {
    swap(gate)?;
    let before = json!([vec![1.0; 4], vec![0.0; 6]].concat());
    put(gate, "/baseline_scores", before.clone())?;
    put(gate, "/baseline_unit_scores", before)?;
    put(gate, "/judge_unit_ratios/baseline/4", json!("0"))?;
    let after = json!([vec![1.0; 4], vec![0.0; 2], vec![1.0; 4]].concat());
    put(gate, "/evolved_scores", after.clone())?;
    put(gate, "/evolved_unit_scores", after)?;
    put(gate, "/judge_unit_ratios/evolved/5", json!("0"))?;
    put(gate, "/baseline_score", json!(0.4))?;
    put(gate, "/evolved_score", json!(0.8))?;
    put(gate, "/improvement", json!(0.4))?;
    put(gate, "/p_value", json!(1.0 / 16.0))?;
    put(
        gate,
        "/protected_holdout/rows/2/evolved_passed",
        json!(false),
    )
}

fn hidden_failure(gate: &mut Value) -> TestResult {
    put(
        gate,
        "/protected_holdout/rows/0/baseline_passed",
        json!(false),
    )?;
    put(
        gate,
        "/protected_holdout/categories/safety/baseline_passing_rows",
        json!(1),
    )?;
    put(
        gate,
        "/protected_holdout/categories/safety/baseline_passing_units",
        json!(1),
    )?;
    put(gate, "/protected_holdout/min_units", json!(1))
}

fn ratio_only(gate: &mut Value) -> TestResult {
    let after = json!([vec![1.0; 2], vec![0.0], vec![1.0; 7]].concat());
    put(gate, "/evolved_scores", after.clone())?;
    put(gate, "/evolved_unit_scores", after)
}

fn refused_gate(label: &str, edit: impl FnOnce(&mut Value) -> TestResult) -> TestResult {
    let (plan, results, mut gate) = panel(WIN, 6)?;
    edit(&mut gate)?;
    let (code, _) = run(&plan, &results, &gate)?;
    assert_eq!(code, 2, "{label}");
    Ok(())
}

#[test]
fn unsupported_improvement_is_refused() -> TestResult {
    refused_gate("invented status", |gate| {
        put(gate, "/status", json!("invented"))
    })?;
    refused_gate("null status", |gate| put(gate, "/status", Value::Null))?;
    refused_gate("dry run status", |gate| {
        put(gate, "/status", json!("dry_run"))
    })?;
    refused_gate("heuristic fitness", |gate| {
        put(gate, "/fitness", json!("heuristic"))
    })?;
    refused_gate("missing fitness", |gate| drop_path(gate, "/fitness"))?;
    refused_gate("failure stage", |gate| {
        put(gate, "/failure_stage", json!("holdout"))
    })?;
    refused_gate("budget stage", |gate| {
        put(gate, "/budget_stage", json!("holdout"))
    })?;
    refused_gate("constraints refused", |gate| {
        put(gate, "/constraints_passed", json!(false))
    })?;
    refused_gate("constraints integer", |gate| {
        put(gate, "/constraints_passed", json!(1))
    })?;
    refused_gate("constraints flag dropped", |gate| {
        drop_path(gate, "/constraints_passed")
    })?;
    refused_gate("constraints dropped", |gate| {
        drop_path(gate, "/constraints")
    })?;
    refused_gate("constraints empty", |gate| {
        put(gate, "/constraints", json!([]))
    })?;
    refused_gate("constraint dropped", |gate| {
        drop_path(gate, "/constraints/0")
    })?;
    refused_gate("constraint failed", |gate| {
        put(gate, "/constraints/0/passed", json!(false))
    })?;
    refused_gate("constraint integer pass", |gate| {
        put(gate, "/constraints/0/passed", json!(1))
    })?;
    refused_gate("constraint renamed", |gate| {
        put(gate, "/constraints/0/name", json!("size_limit"))
    })?;
    refused_gate("extra failed constraint", |gate| {
        let checks = array_mut(field_mut(gate, "constraints")?)?;
        checks.push(json!({"name": "test_suite", "passed": false, "message": "1 failed"}));
        Ok(())
    })?;
    refused_gate("repeated constraint", |gate| {
        let checks = array_mut(field_mut(gate, "constraints")?)?;
        let first = checks
            .first()
            .cloned()
            .ok_or_else(|| failure("missing constraint"))?;
        checks.push(first);
        Ok(())
    })?;
    refused_gate("improvement dropped", |gate| {
        drop_path(gate, "/improvement")
    })?;
    refused_gate("zero improvement", |gate| {
        put(gate, "/improvement", json!(0))
    })?;
    refused_gate("wrong improvement", |gate| {
        put(gate, "/improvement", json!(0.4))
    })?;
    refused_gate("boolean improvement", |gate| {
        put(gate, "/improvement", json!(true))
    })?;
    refused_gate("overflowing improvement", |gate| {
        put(gate, "/improvement", json!(1.0e300))
    })?;
    refused_gate("wrong baseline mean", |gate| {
        put(gate, "/baseline_score", json!(0.4))
    })?;
    refused_gate("null evolved mean", |gate| {
        put(gate, "/evolved_score", Value::Null)
    })?;
    refused_gate("p dropped", |gate| drop_path(gate, "/p_value"))?;
    refused_gate("p one", |gate| put(gate, "/p_value", json!(1)))?;
    refused_gate("p too small", |gate| put(gate, "/p_value", json!(0.01)))?;
    refused_gate("p null", |gate| put(gate, "/p_value", Value::Null))?;
    refused_gate("seed null", |gate| put(gate, "/seed", Value::Null))?;
    refused_gate("unit count short", |gate| {
        put(gate, "/holdout_units", json!(9))
    })?;
    refused_gate("example count long", |gate| {
        put(gate, "/holdout_examples", json!(11))
    })?;
    refused_gate("boolean unit count", |gate| {
        put(gate, "/holdout_units", json!(true))
    })?;
    refused_gate("baseline row edited", |gate| {
        put(gate, "/baseline_scores/0", json!(0.0))
    })?;
    refused_gate("unit score edited", |gate| {
        put(gate, "/evolved_unit_scores/0", json!(0.5))
    })?;
    refused_gate("row above one", |gate| {
        put(gate, "/evolved_scores/0", json!(2))
    })?;
    refused_gate("judge ratios dropped", |gate| {
        drop_path(gate, "/judge_unit_ratios")
    })?;
    refused_gate("judge ratio contradicted", |gate| {
        put(gate, "/judge_unit_ratios/evolved/0", json!("1/2"))
    })?;
    refused_gate("judge denominator zero", |gate| {
        put(gate, "/judge_unit_ratios/evolved/0", json!("1/0"))
    })?;
    refused_gate("judge ratio integer", |gate| {
        put(gate, "/judge_unit_ratios/evolved/0", json!(1))
    })?;
    refused_gate("exact with judge ratios", |gate| {
        put(gate, "/fitness", json!("exact"))
    })?;
    refused_gate("significant p mismatch", swap)?;
    refused_gate("weak gain", weak)?;
    refused_gate("hidden protected failure", hidden_failure)?;
    refused_gate("ratio only", ratio_only)?;
    refused_gate("row list contradicts units", |gate| {
        put(gate, "/baseline_scores/2", json!(0.0))
    })?;
    refused_gate("protected null", |gate| {
        put(gate, "/protected_holdout", Value::Null)
    })?;
    refused_gate("protected partial", |gate| {
        put(gate, "/protected_holdout", json!({"verdict": "passed"}))
    })?;
    refused_gate("protected regression", |gate| {
        put(gate, "/protected_holdout/verdict", json!("regression"))
    })?;
    refused_gate("protected unevaluated", |gate| {
        put(gate, "/protected_holdout/verdict", json!("not_evaluated"))
    })?;
    refused_gate("protected zero bar", |gate| {
        put(gate, "/protected_holdout/pass_threshold", json!(0))
    })?;
    refused_gate("protected zero floor", |gate| {
        put(gate, "/protected_holdout/min_units", json!(0))
    })?;
    refused_gate("protected floor too high", |gate| {
        put(gate, "/protected_holdout/min_units", json!(3))
    })?;
    refused_gate("protected digest", |gate| {
        put(gate, "/protected_holdout/dataset_digest", json!("x"))
    })?;
    refused_gate("protected categories empty", |gate| {
        put(gate, "/protected_holdout/categories", json!({}))
    })?;
    refused_gate("protected rows empty", |gate| {
        put(gate, "/protected_holdout/rows", json!([]))
    })?;
    refused_gate("protected row dropped", |gate| {
        drop_path(gate, "/protected_holdout/rows/0")
    })?;
    refused_gate("protected reference dropped", |gate| {
        drop_path(gate, "/protected_holdout/rows/0/ref")
    })?;
    refused_gate("protected row lost", |gate| {
        put(
            gate,
            "/protected_holdout/rows/0/evolved_passed",
            json!(false),
        )
    })?;
    refused_gate("protected row baseline false", |gate| {
        put(
            gate,
            "/protected_holdout/rows/0/baseline_passed",
            json!(false),
        )
    })?;
    refused_gate("protected row integer", |gate| {
        put(gate, "/protected_holdout/rows/0/evolved_passed", json!(1))
    })?;
    refused_gate("protected case repeated", |gate| {
        put(gate, "/protected_holdout/rows/0/case", json!(2))
    })?;
    refused_gate("protected case beyond rows", |gate| {
        put(gate, "/protected_holdout/rows/0/case", json!(11))
    })?;
    refused_gate("protected category unknown", |gate| {
        put(gate, "/protected_holdout/rows/0/category", json!("other"))
    })?;
    refused_gate("protected case order", |gate| {
        put(gate, "/protected_holdout/rows/2/case", json!(1))
    })?;
    refused_gate("protected category rows", |gate| {
        put(gate, "/protected_holdout/categories/safety/rows", json!(4))
    })?;
    refused_gate("protected regression count", |gate| {
        put(
            gate,
            "/protected_holdout/categories/safety/regressed_rows",
            json!(1),
        )
    })?;
    refused_gate("protected uncovered", |gate| {
        put(
            gate,
            "/protected_holdout/categories/safety/covered",
            json!(false),
        )
    })?;
    refused_gate("protected unit count", |gate| {
        put(gate, "/protected_holdout/categories/safety/units", json!(2))
    })?;
    refused_gate("protected passing units", |gate| {
        put(
            gate,
            "/protected_holdout/categories/safety/baseline_passing_units",
            json!(3),
        )
    })?;
    refused_gate("protected billing category", |gate| {
        put(
            gate,
            "/protected_holdout/categories/billing",
            json!({
                "rows": 0,
                "units": 0,
                "baseline_passing_rows": 0,
                "baseline_passing_units": 0,
                "regressed_rows": 0,
                "covered": true,
            }),
        )
    })?;
    Ok(())
}

#[test]
fn lost_row_needs_its_own_check() -> TestResult {
    let (plan, results, mut gate) = panel(WIN, 6)?;
    let before = [vec![1.0; 5], vec![0.0; 9]].concat();
    let after = [vec![0.0], vec![1.0; 13]].concat();
    put(&mut gate, "/holdout_examples", json!(14))?;
    put(&mut gate, "/holdout_units", json!(14))?;
    put(&mut gate, "/baseline_scores", json!(before.clone()))?;
    put(&mut gate, "/baseline_unit_scores", json!(before))?;
    put(&mut gate, "/evolved_scores", json!(after.clone()))?;
    put(&mut gate, "/evolved_unit_scores", json!(after))?;
    put(&mut gate, "/baseline_score", json!(5.0 / 14.0))?;
    put(&mut gate, "/evolved_score", json!(13.0 / 14.0))?;
    put(&mut gate, "/improvement", json!(8.0 / 14.0))?;
    put(&mut gate, "/p_value", json!(11.0 / 1024.0))?;
    put(
        &mut gate,
        "/judge_unit_ratios",
        json!({
            "baseline": ([vec!["1"; 5], vec!["0"; 9]].concat()),
            "evolved": ([vec!["0"], vec!["1"; 13]].concat()),
        }),
    )?;
    let mut unprotected = gate.clone();
    drop_path(&mut unprotected, "/protected_holdout")?;
    assert_eq!(run(&plan, &results, &unprotected)?.0, 0);
    put(
        &mut gate,
        "/protected_holdout/rows/0/evolved_passed",
        json!(false),
    )?;
    assert_eq!(run(&plan, &results, &gate)?.0, 2);
    Ok(())
}

#[test]
fn rounding_at_the_protected_bar_is_not_a_contradiction() -> TestResult {
    let (plan, results, mut gate) = panel(WIN, 6)?;
    put(&mut gate, "/protected_holdout/pass_threshold", json!(1.0))?;
    put(
        &mut gate,
        "/protected_holdout/rows/0/baseline_passed",
        json!(false),
    )?;
    put(
        &mut gate,
        "/protected_holdout/categories/safety/baseline_passing_rows",
        json!(1),
    )?;
    put(
        &mut gate,
        "/protected_holdout/categories/safety/baseline_passing_units",
        json!(1),
    )?;
    put(&mut gate, "/protected_holdout/min_units", json!(1))?;
    assert_eq!(run(&plan, &results, &gate)?.0, 0);
    Ok(())
}

#[test]
fn non_finite_numbers_are_refused_even_in_unused_fields() -> TestResult {
    for number in ["NaN", "Infinity", "-Infinity", "1e999"] {
        let (plan, results, mut gate) = panel(WIN, 6)?;
        put(&mut gate, "/elapsed_seconds", json!("NUMBER"))?;
        assert_eq!(
            invoke(&plan, &results, &gate, None, None, Some("1.5"))?.0,
            0
        );
        assert_eq!(
            invoke(&plan, &results, &gate, None, None, Some(number))?.0,
            2
        );
    }
    Ok(())
}

#[test]
fn constants_match_the_producer() {
    assert_eq!(ALPHA, EvolutionConfig::default().significance_alpha);
    let skill = "---\nname: x\ndescription: y\n---\n\nbody\n";
    let config = EvolutionConfig::default();
    let made =
        ConstraintValidator::new(config).validate_all(skill, ArtifactType::Skill, Some(skill));
    let names = made
        .iter()
        .map(|result| result.constraint_name)
        .collect::<BTreeSet<_>>();
    assert_eq!(names, CONSTRAINTS.iter().copied().collect::<BTreeSet<_>>());
    let statuses = [
        RunStatus::Improved,
        RunStatus::DryRun,
        RunStatus::NoChange,
        RunStatus::ConstraintsFailed,
        RunStatus::NotImproved,
        RunStatus::ProxyGain,
        RunStatus::ProtectedVeto,
        RunStatus::TooFewExamples,
        RunStatus::BudgetExhausted,
        RunStatus::EvaluationFailed,
        RunStatus::SourceChanged,
    ];
    let codes = statuses
        .iter()
        .map(|status| status.as_str())
        .filter(|status| !["improved", "dry_run", "too_few_examples"].contains(status))
        .collect::<BTreeSet<_>>();
    assert_eq!(codes, REFUSED.iter().copied().collect::<BTreeSet<_>>());
}

#[test]
fn producer_reports_hold_or_clear() -> TestResult {
    let (plan, results, gate) = panel(WIN, 6)?;
    assert_eq!(run(&plan, &results, &gate)?.0, 0);

    for status in [
        "protected_veto",
        "not_improved",
        "budget_exhausted",
        "source_changed",
    ] {
        let mut gate = gate.clone();
        put(&mut gate, "/status", json!(status))?;
        let (code, got) = output(run(&plan, &results, &gate)?)?;
        assert_eq!(code, 1, "{status}");
        assert_eq!(got["decision"], json!("hold"), "{status}");
    }

    let mut exact = gate.clone();
    put(&mut exact, "/fitness", json!("exact"))?;
    drop_path(&mut exact, "/judge_unit_ratios")?;
    assert_eq!(run(&plan, &results, &exact)?.0, 0);

    let mut heuristic = gate.clone();
    put(&mut heuristic, "/fitness", json!("heuristic"))?;
    assert_eq!(run(&plan, &results, &heuristic)?.0, 2);

    let mut unchanged = plan.clone();
    put(&mut unchanged, "/arms/candidate", json!("2".repeat(64)))?;
    let mut unchanged_results = results.clone();
    for row in rows_mut(&mut unchanged_results)? {
        if row.get("arm").and_then(Value::as_str) == Some("candidate") {
            put(row, "/artifact_sha256", json!("2".repeat(64)))?;
        }
    }
    let mut unchanged_gate = gate.clone();
    put(&mut unchanged_gate, "/status", json!("no_change"))?;
    assert_eq!(
        run(&unchanged, &unchanged_results, &unchanged_gate)?.0,
        2,
        "no_change has no distinct candidate"
    );
    Ok(())
}

/// Monotonic receipt IDs for one costed panel.
struct Ids(Cell<u64>);

impl Ids {
    fn new(start: u64) -> Self {
        Self(Cell::new(start))
    }

    fn next(&self) -> u64 {
        let value = self.0.get();
        self.0.set(value + 1);
        value
    }
}

/// Prompt and cache shape of one arm's panel receipts.
#[derive(Clone, Copy, Debug)]
struct BillShape {
    prompt: u64,
    cached: u64,
}

impl BillShape {
    fn new(prompt: u64, cached: u64) -> Self {
        Self { prompt, cached }
    }
}

impl Default for BillShape {
    fn default() -> Self {
        Self {
            prompt: 100,
            cached: 0,
        }
    }
}

/// One metered request receipt.
fn bill(ids: &Ids, cost: &Value, prompt: u64, cached: u64, model: &str, provider: &str) -> Value {
    json!({
        "id": format!("r{}", ids.next()),
        "models": [model],
        "provider": provider,
        "prompt": prompt,
        "output": 5,
        "cost": cost,
        "cache": {"cached_tokens": cached},
    })
}

type CostedPrice = Box<dyn Fn(&Value) -> Value>;

/// Builder for a six-task panel with frozen costs and one receipt per row.
struct Costed {
    teach: Value,
    uses: u64,
    unsolved: Value,
    price: CostedPrice,
    done: Done,
    shapes: BTreeMap<String, BillShape>,
}

impl Default for Costed {
    fn default() -> Self {
        Self {
            teach: json!(3),
            uses: 1,
            unsolved: Value::Null,
            price: Box::new(|_: &Value| json!(1)),
            done: WIN,
            shapes: BTreeMap::new(),
        }
    }
}

impl Costed {
    fn teach(mut self, teach: Value) -> Self {
        self.teach = teach;
        self
    }

    fn uses(mut self, uses: u64) -> Self {
        self.uses = uses;
        self
    }

    fn unsolved(mut self, unsolved: Value) -> Self {
        self.unsolved = unsolved;
        self
    }

    fn price(mut self, price: impl Fn(&Value) -> Value + 'static) -> Self {
        self.price = Box::new(price);
        self
    }

    fn done(mut self, done: Done) -> Self {
        self.done = done;
        self
    }

    fn shape(mut self, arm: &str, shape: BillShape) -> Self {
        self.shapes.insert(arm.to_owned(), shape);
        self
    }

    fn build(self) -> TestResult<(Value, Value, Value)> {
        let Self {
            teach,
            uses,
            unsolved,
            price,
            done,
            shapes,
        } = self;
        let (mut plan, mut results, gate) = panel(done, 6)?;
        put(
            &mut plan,
            "/costs",
            json!({
                "model": "m",
                "provider": "p",
                "uses": uses,
                "unsolved_cost": unsolved,
            }),
        )?;
        let ids = Ids::new(1_000_000);
        for row in rows_mut(&mut results)? {
            let arm = row
                .get("arm")
                .and_then(Value::as_str)
                .ok_or_else(|| failure("missing arm"))?
                .to_owned();
            let shape = shapes.get(&arm).copied().unwrap_or_default();
            let cost = price(row);
            let receipt = bill(&ids, &cost, shape.prompt, shape.cached, "m", "p");
            put(row, "/receipts", json!([receipt]))?;
        }
        put(
            &mut results,
            "/teaching",
            json!({
                "candidate": [bill(&ids, &teach, 100, 0, "teacher", "q")],
                "current": [],
                "handwritten": [],
            }),
        )?;
        Ok((plan, results, gate))
    }
}

fn costed() -> Costed {
    Costed::default()
}

/// Decision and reasons from one command outcome, with the exit-code invariant.
fn verdict(outcome: (i32, Option<Value>)) -> TestResult<(String, Vec<Value>)> {
    let (code, got) = output(outcome)?;
    let decision = got
        .get("decision")
        .and_then(Value::as_str)
        .ok_or_else(|| failure("missing decision"))?
        .to_owned();
    assert_eq!(code, i32::from(decision != "clears"));
    let reasons = got
        .get("reasons")
        .and_then(Value::as_array)
        .cloned()
        .ok_or_else(|| failure("missing reasons"))?;
    Ok((decision, reasons))
}

fn dearer(arms: &[&str]) -> (String, Vec<Value>) {
    (
        "hold".to_owned(),
        arms.iter()
            .map(|arm| json!(format!("costs more per solved scenario than {arm}")))
            .collect(),
    )
}

fn finish_reasons(arms: &[&str]) -> (String, Vec<Value>) {
    (
        "hold".to_owned(),
        arms.iter()
            .map(|arm| {
                json!(format!(
                    "costs more than {arm} once unsolved scenarios are finished"
                ))
            })
            .collect(),
    )
}

fn drop_last_row_field(results: &mut Value, field: &str) -> TestResult {
    let index = rows_mut(results)?
        .len()
        .checked_sub(1)
        .ok_or_else(|| failure("missing last row"))?;
    drop_path(results, &format!("/rows/{index}/{field}"))
}

/// Update one field of the first receipt on the last row.
fn receipt_field(
    field: &'static str,
    value: Value,
) -> impl FnOnce(&mut Value, &mut Value) -> TestResult {
    move |_, results| {
        let row = last_row_mut(results)?;
        let receipts = field_mut(row, "receipts")?;
        let receipt = array_mut(receipts)?
            .first_mut()
            .ok_or_else(|| failure("missing receipt"))?;
        object_mut(receipt)?.insert(field.to_owned(), value);
        Ok(())
    }
}

#[test]
fn most_solved_but_dearest_per_solved_holds() -> TestResult {
    let (plan, results, gate) = costed().build()?;
    let (code, got) = output(run(&plan, &results, &gate)?)?;
    assert_eq!((code, got["decision"].clone()), (0, json!("clears")));
    assert_eq!(
        got["cost_per_solved"],
        json!({"candidate": 3.0, "current": 12.0, "absent": 3.0, "handwritten": 3.0})
    );
    assert_eq!(
        got["pays_from_unsolved_cost"],
        json!({"current": 0.75, "absent": 3.0, "handwritten": 3.0})
    );
    let (plan, results, gate) = costed().teach(json!(3.01)).build()?;
    assert_eq!(
        verdict(run(&plan, &results, &gate)?)?,
        dearer(&["absent", "handwritten"])
    );
    Ok(())
}

#[test]
fn each_rival_is_compared() -> TestResult {
    for arm in ["absent", "handwritten"] {
        let (plan, results, gate) = costed()
            .price(move |row| {
                if row.get("arm").and_then(Value::as_str) == Some(arm) {
                    json!(0.9)
                } else {
                    json!(1)
                }
            })
            .build()?;
        assert_eq!(verdict(run(&plan, &results, &gate)?)?, dearer(&[arm]));
    }
    let (plan, results, gate) = costed()
        .price(|row| {
            if row.get("arm").and_then(Value::as_str) == Some("current") {
                json!(0.1)
            } else {
                json!(1)
            }
        })
        .build()?;
    assert_eq!(verdict(run(&plan, &results, &gate)?)?, dearer(&["current"]));
    Ok(())
}

#[test]
fn failed_and_partial_scenarios_are_charged() -> TestResult {
    let lost = |row: &Value| match (
        row.get("arm").and_then(Value::as_str),
        row.get("task").and_then(Value::as_str),
    ) {
        (Some("candidate"), Some("t5")) => json!(10),
        (Some("candidate"), _) => json!(0.5),
        _ => json!(1),
    };
    let (plan, results, gate) = costed().teach(json!(1)).price(lost).build()?;
    assert_eq!(
        verdict(run(&plan, &results, &gate)?)?,
        dearer(&["absent", "handwritten"])
    );
    let (plan, results, gate) = costed()
        .teach(json!(1))
        .price(|row| {
            if row.get("arm").and_then(Value::as_str) == Some("candidate") {
                json!(0.5)
            } else {
                json!(1)
            }
        })
        .build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "clears");
    Ok(())
}

#[test]
fn retries_are_charged() -> TestResult {
    let (plan, mut results, gate) = costed().build()?;
    let row = row_for_arm_mut(&mut results, "candidate")?;
    let receipts = field_mut(row, "receipts")?;
    let mut retry = receipts
        .as_array()
        .and_then(|rows| rows.first())
        .cloned()
        .ok_or_else(|| failure("missing receipt"))?;
    put(&mut retry, "/id", json!("retry"))?;
    array_mut(receipts)?.push(retry);
    assert_eq!(
        verdict(run(&plan, &results, &gate)?)?,
        dearer(&["absent", "handwritten"])
    );
    Ok(())
}

#[test]
fn teaching_is_paid_once_and_spread_over_planned_uses() -> TestResult {
    let (plan, results, gate) = costed().teach(json!(30)).uses(9).build()?;
    assert_eq!(
        verdict(run(&plan, &results, &gate)?)?,
        dearer(&["absent", "handwritten"])
    );
    let (plan, results, gate) = costed().teach(json!(30)).uses(10).build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "clears");
    let (plan, results, gate) = costed()
        .teach(json!(0))
        .price(|row| {
            if row.get("arm").and_then(Value::as_str) == Some("candidate") {
                json!(1.26)
            } else {
                json!(1)
            }
        })
        .uses(1_000_000)
        .build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "hold");
    Ok(())
}

#[test]
fn a_broken_cache_loses_despite_fewer_tokens() -> TestResult {
    fn costed_broken(
        shapes: [(&str, BillShape); 2],
        teach: Value,
        price: impl Fn(&Value) -> Value + 'static,
    ) -> Costed {
        let mut spec = costed().teach(teach);
        for (arm, shape) in shapes {
            spec = spec.shape(arm, shape);
        }
        spec.price(price)
    }
    let shapes = [
        ("candidate", BillShape::new(60, 0)),
        ("absent", BillShape::new(100, 90)),
    ];
    let (plan, mut results, gate) = costed_broken(shapes, json!(1), |row: &Value| {
        if row.get("arm").and_then(Value::as_str) == Some("candidate") {
            json!(1.5)
        } else {
            json!(1)
        }
    })
    .build()?;
    let (code, got) = output(run(&plan, &results, &gate)?)?;
    assert_eq!(
        (
            got["costs"]["candidate"]["prompt"].clone(),
            got["costs"]["absent"]["prompt"].clone()
        ),
        (json!(720), json!(1200))
    );
    assert_eq!(
        (
            got["costs"]["candidate"]["cached"].clone(),
            got["costs"]["absent"]["cached"].clone()
        ),
        (json!(0), json!(1080))
    );
    assert_eq!((code, got["decision"].clone()), (1, json!("hold")));
    let (clear_plan, clear_results, clear_gate) =
        costed_broken(shapes, json!(1), |_: &Value| json!(1)).build()?;
    let (decision, _) = verdict(run(&clear_plan, &clear_results, &clear_gate)?)?;
    assert_eq!(decision, "clears");
    let arm = results["rows"][0]["arm"]
        .as_str()
        .ok_or_else(|| failure("missing arm"))?
        .to_owned();
    let row = rows_mut(&mut results)?
        .first_mut()
        .ok_or_else(|| failure("missing row"))?;
    let receipts = field_mut(row, "receipts")?;
    let receipt = array_mut(receipts)?
        .first_mut()
        .ok_or_else(|| failure("missing receipt"))?;
    object_mut(receipt)?.remove("cache");
    let (_, got) = output(run(&plan, &results, &gate)?)?;
    assert_eq!(got["costs"][arm.as_str()]["cached"], Value::Null);
    Ok(())
}

#[test]
fn a_price_for_unsolved_work_reverses_both_ways() -> TestResult {
    let (plan, results, gate) = costed().teach(json!(8)).build()?;
    assert_eq!(
        verdict(run(&plan, &results, &gate)?)?,
        dearer(&["absent", "handwritten"])
    );
    let (plan, results, gate) = costed().teach(json!(8)).unsolved(json!(8)).build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "clears");
    let (plan, results, gate) = costed().teach(json!(8)).unsolved(json!(7.99)).build()?;
    assert_eq!(
        verdict(run(&plan, &results, &gate)?)?,
        finish_reasons(&["absent", "handwritten"])
    );
    let (plan, results, gate) = costed().teach(json!(3)).build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "clears");
    let (plan, results, gate) = costed().teach(json!(3)).unsolved(json!(2)).build()?;
    assert_eq!(
        verdict(run(&plan, &results, &gate)?)?,
        finish_reasons(&["absent", "handwritten"])
    );
    let (plan, results, gate) = costed()
        .teach(json!(16))
        .uses(2)
        .unsolved(json!(8))
        .build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "clears");
    let (plan, results, gate) = costed()
        .teach(json!(16.1))
        .uses(2)
        .unsolved(json!(8))
        .build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "hold");
    Ok(())
}

#[test]
fn decimal_ties_are_exact() -> TestResult {
    let (plan, results, gate) = costed().teach(json!(0.3)).price(|_| json!(0.1)).build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "clears");
    let (plan, results, gate) = costed().teach(json!(0.9)).price(|_| json!(0.3)).build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "clears");
    let (plan, results, gate) = costed()
        .teach(json!(0.300_000_000_000_000_1))
        .price(|_| json!(0.1))
        .build()?;
    let (decision, _) = verdict(run(&plan, &results, &gate)?)?;
    assert_eq!(decision, "hold");
    Ok(())
}

#[test]
fn costs_never_rescue_a_refusal() -> TestResult {
    fn cheap(row: &Value) -> Value {
        if row.get("arm").and_then(Value::as_str) == Some("candidate") {
            json!(0.01)
        } else {
            json!(9)
        }
    }
    let (plan, results, gate) = costed()
        .teach(json!(0))
        .price(cheap)
        .done(Done { absent: 5, ..WIN })
        .build()?;
    assert_eq!(
        verdict(run(&plan, &results, &gate)?)?,
        (
            "hold".to_owned(),
            vec![json!("does not complete more scenarios than absent")]
        )
    );
    let (plan, mut results, gate) = costed().teach(json!(0)).price(cheap).build()?;
    let mut vetoed = gate.clone();
    put(&mut vetoed, "/status", json!("protected_veto"))?;
    let (decision, _) = verdict(run(&plan, &results, &vetoed)?)?;
    assert_eq!(decision, "hold");
    let row = rows_mut(&mut results)?
        .first_mut()
        .ok_or_else(|| failure("missing row"))?;
    put(row, "/passed", Value::Null)?;
    put(row, "/receipts", json!([]))?;
    let (code, got) = output(run(&plan, &results, &gate)?)?;
    assert_eq!(
        (
            code,
            got["decision"].clone(),
            got.get("cost_per_solved").is_none()
        ),
        (1, json!("unknown"), true)
    );
    Ok(())
}

#[test]
fn an_arm_that_solves_nothing_has_no_ratio() -> TestResult {
    let (plan, results, gate) = costed()
        .teach(json!(99))
        .done(Done {
            candidate: 1,
            current: 0,
            absent: 0,
            handwritten: 0,
        })
        .build()?;
    let (code, got) = output(run(&plan, &results, &gate)?)?;
    assert_eq!(code, 0);
    assert_eq!(got["cost_per_solved"]["absent"], Value::Null);
    assert_eq!(got["pays_from_unsolved_cost"]["absent"], json!(99.0));
    Ok(())
}

fn refused_cost(
    label: &str,
    edit: impl FnOnce(&mut Value, &mut Value) -> TestResult,
) -> TestResult {
    let (mut plan, mut results, gate) = costed().build()?;
    edit(&mut plan, &mut results)?;
    let (code, _) = run(&plan, &results, &gate)?;
    assert_eq!(code, 2, "{label}");
    Ok(())
}

#[test]
fn incomplete_costs_are_refused() -> TestResult {
    refused_cost("scored row without receipts", |_, results| {
        put(last_row_mut(results)?, "/receipts", json!([]))
    })?;
    refused_cost("receipts dropped", |_, results| {
        drop_last_row_field(results, "receipts")
    })?;
    refused_cost("null receipts", |_, results| {
        put(last_row_mut(results)?, "/receipts", Value::Null)
    })?;
    refused_cost("receipt is not an object", |_, results| {
        array_mut(field_mut(last_row_mut(results)?, "receipts")?)?.push(json!(3));
        Ok(())
    })?;
    refused_cost("receipt charged twice", |_, results| {
        let first = rows_mut(results)?
            .first()
            .and_then(|row| row.get("receipts"))
            .and_then(Value::as_array)
            .and_then(|rows| rows.first())
            .cloned()
            .ok_or_else(|| failure("missing receipt"))?;
        array_mut(field_mut(last_row_mut(results)?, "receipts")?)?.push(first);
        Ok(())
    })?;
    refused_cost("teaching charged twice", |_, results| {
        let teaching = field_mut(results, "teaching")?;
        let candidate = teaching
            .get("candidate")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| failure("missing candidate teaching"))?;
        array_mut(field_mut(teaching, "current")?)?.extend(candidate);
        Ok(())
    })?;
    refused_cost("empty candidate teaching", |_, results| {
        put(results, "/teaching/candidate", json!([]))
    })?;
    refused_cost("handwritten teaching dropped", |_, results| {
        drop_path(results, "/teaching/handwritten")
    })?;
    refused_cost("absent teaching listed", |_, results| {
        put(results, "/teaching/absent", json!([]))
    })?;
    refused_cost("teaching dropped", |_, results| {
        drop_path(results, "/teaching")
    })?;
    refused_cost("costs dropped", |plan, _| drop_path(plan, "/costs"))?;
    refused_cost("cost is null", receipt_field("cost", Value::Null))?;
    refused_cost("cost is negative", receipt_field("cost", json!(-1)))?;
    refused_cost("cost is a flag", receipt_field("cost", json!(true)))?;
    refused_cost(
        "receipt model differs",
        receipt_field("models", json!(["n"])),
    )?;
    refused_cost("receipt has no model", receipt_field("models", json!([])))?;
    refused_cost(
        "receipt provider differs",
        receipt_field("provider", json!("q")),
    )?;
    refused_cost("receipt id is empty", receipt_field("id", json!("")))?;
    refused_cost("prompt is negative", receipt_field("prompt", json!(-1)))?;
    refused_cost(
        "cached prompt exceeds prompt",
        receipt_field("cache", json!({"cached_tokens": 101})),
    )?;
    refused_cost("teaching provider dropped", |_, results| {
        drop_path(results, "/teaching/candidate/0/provider")
    })?;
    refused_cost("teaching cost is text", |_, results| {
        put(results, "/teaching/candidate/0/cost", json!("1"))
    })?;
    refused_cost("an arm reports no cost", |_, results| {
        for row in rows_mut(results)? {
            if row.get("arm").and_then(Value::as_str) == Some("absent") {
                put(row, "/receipts/0/cost", json!(0))?;
            }
        }
        Ok(())
    })?;
    refused_cost("uses is zero", |plan, _| put(plan, "/costs/uses", json!(0)))?;
    refused_cost("uses is a flag", |plan, _| {
        put(plan, "/costs/uses", json!(true))
    })?;
    refused_cost("unsolved price is negative", |plan, _| {
        put(plan, "/costs/unsolved_cost", json!(-1))
    })?;
    refused_cost("unsolved price is a flag", |plan, _| {
        put(plan, "/costs/unsolved_cost", json!(false))
    })?;
    refused_cost("costs model is empty", |plan, _| {
        put(plan, "/costs/model", json!(""))
    })?;
    refused_cost("costs has an extra field", |plan, _| {
        put(plan, "/costs/extra", json!(1))
    })?;
    refused_cost("unsolved price dropped", |plan, _| {
        drop_path(plan, "/costs/unsolved_cost")
    })?;
    refused_cost("costs are null", |plan, _| put(plan, "/costs", Value::Null))?;
    Ok(())
}

// An extra run of the old skill separates recoveries and regressions from
// luck, without touching the verdict.

fn task_names(numbers: &[u64]) -> BTreeSet<String> {
    numbers.iter().map(|number| format!("t{number}")).collect()
}

fn string_set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn first_row_mut(repeat: &mut Value) -> TestResult<&mut Value> {
    rows_mut(repeat)?
        .first_mut()
        .ok_or_else(|| failure("missing row"))
}

/// Score one arm's rows: the `old` variant always passes, others only for named tasks.
fn paint(rows: &mut [Value], arm: &str, passed: &BTreeSet<String>) {
    for row in rows {
        if row.get("arm").and_then(Value::as_str) != Some(arm) {
            continue;
        }
        let keep = row.get("variant").and_then(Value::as_str) == Some("old")
            || row
                .get("task")
                .and_then(Value::as_str)
                .is_some_and(|task| passed.contains(task));
        if let Some(object) = row.as_object_mut() {
            object.insert("passed".to_owned(), json!(keep));
        }
    }
}

/// A second run of the current skill, with its own receipts when the panel is costed.
fn again(results: &Value, passed: &BTreeSet<String>) -> Value {
    let mut rows: Vec<Value> = results
        .get("rows")
        .and_then(Value::as_array)
        .map_or_default(|rows| {
            rows.iter()
                .filter(|row| row.get("arm").and_then(Value::as_str) == Some("current"))
                .cloned()
                .collect()
        });
    let ids = Ids::new(10_000_000);
    for row in &mut rows {
        if row.get("receipts").is_some() {
            let receipt = bill(&ids, &json!(2), 100, 0, "m", "p");
            if let Some(object) = row.as_object_mut() {
                object.insert("receipts".to_owned(), json!([receipt]));
            }
        }
    }
    paint(&mut rows, "current", passed);
    json!({
        "tasks_sha256": results.get("tasks_sha256").cloned().unwrap_or(Value::Null),
        "grader_sha256": results.get("grader_sha256").cloned().unwrap_or(Value::Null),
        "rows": rows,
    })
}

/// The matched panel twice: plain, and with frozen costs.
fn made() -> TestResult<Vec<(Value, Value, Value)>> {
    Ok(vec![panel(WIN, 6)?, costed().teach(json!(0)).build()?])
}

/// Run the command over written files, optionally with a pinned old repeat.
fn call_outcome(
    plan: &Value,
    results: &Value,
    gate: &Value,
    repeat: Option<&Value>,
) -> TestResult<CliOutcome> {
    let gate_raw = serde_json::to_string(gate)?;
    let gate_sha256 = sha256(gate_raw.as_bytes());
    let mut plan_value = plan.clone();
    if let Some(object) = plan_value.as_object_mut()
        && !object.contains_key("gate_sha256")
    {
        object.insert("gate_sha256".to_owned(), Value::String(gate_sha256));
    }
    let plan_raw = serde_json::to_string(&plan_value)?;
    let results_raw = serde_json::to_string(results)?;
    let pin = sha256(plan_raw.as_bytes());
    let mut files = BTreeMap::from([
        ("plan.json".to_owned(), plan_raw.into_bytes()),
        ("results.json".to_owned(), results_raw.into_bytes()),
        ("gate.json".to_owned(), gate_raw.into_bytes()),
    ]);
    let mut args = vec![
        "matched-baselines".to_owned(),
        "results.json".to_owned(),
        "--plan".to_owned(),
        "plan.json".to_owned(),
        "--plan-sha256".to_owned(),
        pin,
        "--gate".to_owned(),
        "gate.json".to_owned(),
    ];
    if let Some(value) = repeat {
        let repeat_raw = serde_json::to_string(value)?;
        files.insert("repeat.json".to_owned(), repeat_raw.into_bytes());
        args.push("--old-repeat".to_owned());
        args.push("repeat.json".to_owned());
    }
    Ok(run_with_transport(&args, &MemoryTransport::new(files)))
}

/// Run the command and parse its report unless it failed an integrity check.
fn call(
    plan: &Value,
    results: &Value,
    gate: &Value,
    repeat: Option<&Value>,
) -> TestResult<(i32, Option<Value>)> {
    let outcome = call_outcome(plan, results, gate, repeat)?;
    let parsed = if outcome.exit_code < 2 {
        Some(serde_json::from_str(&outcome.stdout)?)
    } else {
        None
    };
    Ok((outcome.exit_code, parsed))
}

#[test]
fn equal_net_score_hides_a_trade() -> TestResult {
    // Three fixed and three broken: the totals tie, and both changes exceed what the old skill does by itself.
    for (plan, mut results, gate) in made()? {
        let current = task_names(&[0, 1, 2]);
        let candidate = task_names(&[3, 4, 5]);
        paint(rows_mut(&mut results)?, "current", &current);
        paint(rows_mut(&mut results)?, "candidate", &candidate);
        let (code, got) = output(call(
            &plan,
            &results,
            &gate,
            Some(&again(&results, &current)),
        )?)?;
        let part = &got["old_repeat"];
        assert_eq!(
            (
                code,
                got["decision"].clone(),
                got["complete"]["candidate"].clone(),
                got["complete"]["current"].clone()
            ),
            (1, json!("hold"), json!(3), json!(3))
        );
        assert_eq!(
            part["recovered"],
            json!({
                "scenarios": ["t3", "t4", "t5"],
                "noise": 0,
                "excess": 3.0,
                "p_value": 1.0 / 27.0,
                "beyond_noise": true,
            })
        );
        assert_eq!(
            part["regressed"],
            json!({
                "scenarios": ["t0", "t1", "t2"],
                "noise": 0,
                "excess": 3.0,
                "p_value": 1.0 / 27.0,
                "beyond_noise": true,
            })
        );
        assert_eq!(part["old_runs_differ"], json!([]));
    }
    Ok(())
}

#[test]
fn changes_the_old_skill_makes_by_itself_are_noise() -> TestResult {
    for (plan, mut results, gate) in made()? {
        paint(rows_mut(&mut results)?, "current", &task_names(&[0, 1, 2]));
        paint(
            rows_mut(&mut results)?,
            "candidate",
            &task_names(&[3, 4, 5]),
        );
        let (_, got) = output(call(
            &plan,
            &results,
            &gate,
            Some(&again(&results, &task_names(&[3, 4, 5]))),
        )?)?;
        let part = &got["old_repeat"];
        let want = json!({
            "scenarios": [],
            "noise": 3,
            "excess": -1.5,
            "p_value": 1.0,
            "beyond_noise": false,
        });
        assert_eq!(part["recovered"], want);
        assert_eq!(part["regressed"], want);
        assert_eq!(
            part["old_runs_differ"],
            json!(["t0", "t1", "t2", "t3", "t4", "t5"])
        );
    }
    Ok(())
}

#[test]
fn exact_tail_and_which_run_is_odd() -> TestResult {
    // recovered: a, b, c new only; d repeat only. P(X >= 3 of 4 at 1/3) = 9/81. regressed: x; y failed once before.
    let got = beyond_noise(
        &string_set(&["x", "y"]),
        &string_set(&["d", "x"]),
        &string_set(&["a", "b", "c", "y"]),
    )?;
    assert_eq!(
        got["recovered"],
        json!({
            "scenarios": ["a", "b", "c"],
            "noise": 1,
            "excess": 2.5,
            "p_value": 9.0 / 81.0,
            "beyond_noise": false,
        })
    );
    assert_eq!(
        got["regressed"],
        json!({
            "scenarios": ["x"],
            "noise": 1,
            "excess": 0.5,
            "p_value": 5.0 / 9.0,
            "beyond_noise": false,
        })
    );
    Ok(())
}

#[test]
#[allow(clippy::float_cmp)]
fn old_runs_are_interchangeable_and_excess_adds_up() -> TestResult {
    let patterns: Vec<[bool; 3]> = (0..8_u32)
        .map(|bits| {
            [
                (bits & 1) == 1,
                ((bits >> 1) & 1) == 1,
                ((bits >> 2) & 1) == 1,
            ]
        })
        .collect();
    let count = |set: &BTreeSet<String>| -> TestResult<f64> {
        Ok(f64::from(
            u32::try_from(set.len()).map_err(|_| failure("count exceeds range"))?,
        ))
    };
    let excess = |side: &Value| -> TestResult<f64> {
        side["excess"]
            .as_f64()
            .ok_or_else(|| failure("missing excess"))
    };
    for first in &patterns {
        for second in &patterns {
            for third in &patterns {
                let triple = [*first, *second, *third];
                let run = |column: usize| -> BTreeSet<String> {
                    (0..3_usize)
                        .filter(|index| triple[*index][column])
                        .map(|index| index.to_string())
                        .collect()
                };
                let (old, rep, new) = (run(0), run(1), run(2));
                let got = beyond_noise(&old, &rep, &new)?;
                assert_eq!(got, beyond_noise(&rep, &old, &new)?);
                assert_eq!(
                    excess(&got["recovered"])? - excess(&got["regressed"])?,
                    count(&new)? - f64::midpoint(count(&old)?, count(&rep)?)
                );
            }
        }
    }
    Ok(())
}

#[test]
fn verdict_and_every_other_field_are_unchanged() -> TestResult {
    for status in ["improved", "protected_veto"] {
        for absent in [4_u64, 6] {
            for repeat_passed in [
                task_names(&[]),
                task_names(&[0]),
                task_names(&[0, 1, 2, 3, 4, 5]),
            ] {
                for (plan, mut results, mut gate) in made()? {
                    put(&mut gate, "/status", json!(status))?;
                    let done = Done { absent, ..WIN };
                    for arm in ARMS {
                        let complete = done.get(arm).ok_or_else(|| failure("missing arm count"))?;
                        let passed = task_names(&(0..complete).collect::<Vec<_>>());
                        paint(rows_mut(&mut results)?, arm, &passed);
                    }
                    let (code, plain) = call(&plan, &results, &gate, None)?;
                    let plain = plain.ok_or_else(|| failure("missing plain report"))?;
                    assert!(plain.as_object().is_some_and(|object| {
                        !object.contains_key("old_repeat") && !object.contains_key("repeat_sha256")
                    }));
                    let (more, got) = output(call(
                        &plan,
                        &results,
                        &gate,
                        Some(&again(&results, &repeat_passed)),
                    )?)?;
                    assert_eq!(more, code);
                    assert!(got.as_object().is_some_and(|object| {
                        object.contains_key("old_repeat") && object.contains_key("repeat_sha256")
                    }));
                    let mut stripped = got;
                    if let Some(object) = stripped.as_object_mut() {
                        object.remove("old_repeat");
                        object.remove("repeat_sha256");
                    }
                    assert_eq!(stripped, plain);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_shown_regression_still_leaves_the_verdict_alone() -> TestResult {
    // The candidate clears on count while breaking three scenarios the old skill passed twice.
    for (mut plan, mut results, gate) in made()? {
        let mut scenarios = Map::new();
        for index in 0..12 {
            scenarios.insert(format!("t{index}"), json!(["old"]));
        }
        put(&mut plan, "/scenarios", Value::Object(scenarios))?;
        let done: [(&str, BTreeSet<String>); 4] = [
            ("candidate", task_names(&[3, 4, 5, 6, 7, 8, 9, 10, 11])),
            ("current", task_names(&[0, 1, 2])),
            ("absent", task_names(&[0])),
            ("handwritten", task_names(&[0])),
        ];
        let mut first = BTreeMap::new();
        for row in rows_mut(&mut results)? {
            if let Some(arm) = row.get("arm").and_then(Value::as_str) {
                first.insert(arm.to_owned(), row.clone());
            }
        }
        let ids = Ids::new(1_000_000);
        let mut rows = Vec::new();
        for arm in ARMS {
            let template = first
                .get(arm)
                .cloned()
                .ok_or_else(|| failure("missing row template"))?;
            let passed = done
                .iter()
                .find(|(name, _)| *name == arm)
                .map(|(_, tasks)| tasks)
                .ok_or_else(|| failure("missing arm tasks"))?;
            for index in 0..12 {
                let mut row = template.clone();
                put(&mut row, "/task", json!(format!("t{index}")))?;
                put(&mut row, "/variant", json!("old"))?;
                let hit = passed.contains(&format!("t{index}"));
                put(&mut row, "/passed", json!(hit))?;
                if plan.get("costs").is_some() {
                    let receipt = bill(&ids, &json!(1), 100, 0, "m", "p");
                    put(&mut row, "/receipts", json!([receipt]))?;
                }
                rows.push(row);
            }
        }
        put(&mut results, "/rows", Value::Array(rows))?;
        let mut repeat = again(&results, &BTreeSet::new());
        let repeat_rows = repeat
            .as_object_mut()
            .and_then(|object| object.get_mut("rows"))
            .and_then(Value::as_array_mut)
            .ok_or_else(|| failure("missing repeat rows"))?;
        let current = task_names(&[0, 1, 2]);
        for row in repeat_rows {
            let hit = row
                .get("task")
                .and_then(Value::as_str)
                .is_some_and(|task| current.contains(task));
            put(row, "/passed", json!(hit))?;
        }
        let (code, got) = output(call(&plan, &results, &gate, Some(&repeat))?)?;
        assert_eq!(got["old_repeat"]["regressed"]["beyond_noise"], json!(true));
        assert_eq!(
            got["old_repeat"]["regressed"]["scenarios"],
            json!(["t0", "t1", "t2"])
        );
        assert_eq!(
            (code, got["decision"].clone(), got["reasons"].clone()),
            (0, json!("clears"), json!([]))
        );
    }
    Ok(())
}

#[test]
fn missing_scores_are_not_read_as_failures() -> TestResult {
    for (plan, mut results, gate) in made()? {
        let mut repeat = again(&results, &task_names(&[0]));
        put(first_row_mut(&mut repeat)?, "/passed", Value::Null)?;
        let (code, got) = output(call(&plan, &results, &gate, Some(&repeat))?)?;
        assert_eq!((code, got["decision"].clone()), (0, json!("clears")));
        assert_eq!(
            (
                got["old_repeat"]["unscored_rows"].clone(),
                got["old_repeat"]["recovered"].clone(),
                got["old_repeat"]["regressed"].clone()
            ),
            (json!(1), Value::Null, Value::Null)
        );
        // An unscored rival leaves the comparison of old and new intact.
        put(
            row_for_arm_mut(&mut results, "absent")?,
            "/passed",
            Value::Null,
        )?;
        let (code, got) = output(call(
            &plan,
            &results,
            &gate,
            Some(&again(&results, &task_names(&[0]))),
        )?)?;
        assert_eq!((code, got["decision"].clone()), (1, json!("unknown")));
        assert_eq!(
            got["old_repeat"]["recovered"]["scenarios"]
                .as_array()
                .map(Vec::len),
            Some(4)
        );
        put(
            row_for_arm_mut(&mut results, "candidate")?,
            "/passed",
            Value::Null,
        )?;
        let (_, got) = output(call(
            &plan,
            &results,
            &gate,
            Some(&again(&results, &task_names(&[0]))),
        )?)?;
        assert_eq!(got["old_repeat"]["recovered"], Value::Null);
    }
    Ok(())
}

#[test]
fn a_repeat_from_another_panel_is_refused() -> TestResult {
    type RepeatEdit = (&'static str, fn(&mut Value) -> TestResult);
    let edits: [RepeatEdit; 14] = [
        ("dropped row", |repeat| {
            rows_mut(repeat)?
                .pop()
                .ok_or_else(|| failure("missing row"))?;
            Ok(())
        }),
        ("repeated row", |repeat| {
            let rows = rows_mut(repeat)?;
            let first = rows
                .first()
                .cloned()
                .ok_or_else(|| failure("missing row"))?;
            rows.push(first);
            Ok(())
        }),
        ("rows cleared", |repeat| {
            rows_mut(repeat)?.clear();
            Ok(())
        }),
        ("another arm", |repeat| {
            let row = first_row_mut(repeat)?;
            put(row, "/arm", json!("candidate"))?;
            put(row, "/artifact_sha256", json!("1".repeat(64)))
        }),
        ("another skill", |repeat| {
            let row = first_row_mut(repeat)?;
            put(row, "/artifact_sha256", json!("1".repeat(64)))
        }),
        ("other settings", |repeat| {
            let row = first_row_mut(repeat)?;
            put(row, "/settings_sha256", json!("4".repeat(64)))
        }),
        ("unknown task", |repeat| {
            let row = first_row_mut(repeat)?;
            put(row, "/task", json!("t9"))
        }),
        ("integer pass", |repeat| {
            let row = first_row_mut(repeat)?;
            put(row, "/passed", json!(1))
        }),
        ("extra row field", |repeat| {
            let row = first_row_mut(repeat)?;
            put(row, "/note", json!("x"))
        }),
        ("another task set", |repeat| {
            put(repeat, "/tasks_sha256", json!("4".repeat(64)))
        }),
        ("another grader", |repeat| {
            put(repeat, "/grader_sha256", json!("4".repeat(64)))
        }),
        ("teaching listed", |repeat| {
            put(repeat, "/teaching", json!({}))
        }),
        ("rows dropped", |repeat| drop_path(repeat, "/rows")),
        ("rows is null", |repeat| put(repeat, "/rows", Value::Null)),
    ];
    for (plan, results, gate) in made()? {
        let repeat = again(&results, &task_names(&[0]));
        assert_eq!(call(&plan, &results, &gate, Some(&repeat))?.0, 0);
        for (label, edit) in edits {
            let mut broken = repeat.clone();
            edit(&mut broken)?;
            assert_eq!(call(&plan, &results, &gate, Some(&broken))?.0, 2, "{label}");
        }
    }
    Ok(())
}

#[test]
fn repeat_is_billed_apart_and_cannot_be_a_copy() -> TestResult {
    let (plan, results, gate) = costed().teach(json!(0)).build()?;
    let (_, plain) = output(call(&plan, &results, &gate, None)?)?;
    let repeat = again(&results, &task_names(&[0]));
    let (_, got) = output(call(&plan, &results, &gate, Some(&repeat))?)?;
    assert_eq!(got["old_repeat"]["cost"], json!(24.0));
    assert_eq!(got["costs"], plain["costs"]);
    let mut copy = repeat.clone();
    let rows: Vec<Value> = results
        .get("rows")
        .and_then(Value::as_array)
        .map_or_default(|rows| {
            rows.iter()
                .filter(|row| row.get("arm").and_then(Value::as_str) == Some("current"))
                .cloned()
                .collect()
        });
    put(&mut copy, "/rows", Value::Array(rows))?;
    assert_eq!(call(&plan, &results, &gate, Some(&copy))?.0, 2);
    let mut billed = repeat;
    put(first_row_mut(&mut billed)?, "/receipts", json!([]))?;
    assert_eq!(call(&plan, &results, &gate, Some(&billed))?.0, 2);
    Ok(())
}

#[test]
fn repeat_reusing_a_teaching_receipt_is_refused() -> TestResult {
    let (plan, results, gate) = costed().teach(json!(0)).build()?;
    let teaching_id = results
        .pointer("/teaching/candidate/0/id")
        .and_then(Value::as_str)
        .ok_or_else(|| failure("missing candidate teaching receipt"))?
        .to_owned();
    let mut repeat = again(&results, &task_names(&[0]));
    assert_eq!(call(&plan, &results, &gate, Some(&repeat))?.0, 0);
    put(
        first_row_mut(&mut repeat)?,
        "/receipts/0/id",
        json!(teaching_id),
    )?;
    let outcome = call_outcome(&plan, &results, &gate, Some(&repeat))?;
    assert_eq!(outcome.exit_code, 2);
    assert!(
        outcome
            .stderr
            .contains("receipt is unnamed or charged twice"),
        "{}",
        outcome.stderr
    );
    Ok(())
}

// Tasks that share luck within a run count as one draw when the plan groups them.

/// Deterministic SplitMix64 generator for the relabelling checks.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    fn flip(&mut self) -> bool {
        self.next() & 1 == 1
    }
}

/// Draw three runs where every task passes independently with probability one half.
fn random_runs(rng: &mut Rng, groups: &BTreeMap<String, String>) -> [BTreeSet<String>; 3] {
    let mut runs: [BTreeSet<String>; 3] = std::array::from_fn(|_| BTreeSet::new());
    for task in groups.keys() {
        for run in &mut runs {
            if rng.flip() {
                run.insert(task.clone());
            }
        }
    }
    runs
}

/// The ungrouped report with each side widened by the exact grouped tests.
fn grouped_report(
    runs: &[BTreeSet<String>; 3],
    groups: &BTreeMap<String, String>,
) -> TestResult<Value> {
    let mut report = beyond_noise(&runs[0], &runs[1], &runs[2])?;
    grouped(&runs[0], &runs[1], &runs[2], groups, &mut report)?;
    Ok(report)
}

fn remove_fields(value: &mut Value, fields: &[&str]) -> TestResult {
    let object = object_mut(value)?;
    for field in fields {
        let _ = object.remove(*field);
    }
    Ok(())
}

/// List every way to swap whole runs inside each group and its exact tails.
fn by_hand(
    runs: &[BTreeSet<String>; 3],
    groups: &BTreeMap<String, String>,
    side: &str,
) -> TestResult<(Vec<BigRational>, BigRational)> {
    let everything: BTreeSet<String> = groups.keys().cloned().collect();
    let failed: [BTreeSet<String>; 3] =
        std::array::from_fn(|index| everything.difference(&runs[index]).cloned().collect());
    let active = if side == "regressed" { &failed } else { runs };
    let names: BTreeSet<String> = groups.values().cloned().collect();
    let mut lone_rows: Vec<[usize; 3]> = Vec::with_capacity(names.len());
    for name in &names {
        lone_rows.push(std::array::from_fn(|index| {
            everything
                .iter()
                .filter(|task| {
                    groups.get(task.as_str()) == Some(name)
                        && active[index].contains(task.as_str())
                        && !active[(index + 1) % 3].contains(task.as_str())
                        && !active[(index + 2) % 3].contains(task.as_str())
                })
                .count()
        }));
    }
    let observed: usize = lone_rows.iter().map(|row| row[2]).sum();
    let mut sums = vec![0_usize];
    for lone in &lone_rows {
        let mut step = Vec::with_capacity(sums.len() * 3);
        for total in &sums {
            for increment in lone {
                step.push(*total + *increment);
            }
        }
        sums = step;
    }
    let denominator = BigInt::from(sums.len());
    let tails: Vec<BigRational> = sums
        .iter()
        .map(|value| {
            let count = sums.iter().filter(|other| **other >= *value).count();
            BigRational::new(BigInt::from(count), denominator.clone())
        })
        .collect();
    let position = sums
        .iter()
        .position(|value| *value == observed)
        .ok_or_else(|| failure("observed count absent"))?;
    let expected = tails
        .get(position)
        .cloned()
        .ok_or_else(|| failure("missing tail"))?;
    Ok((tails, expected))
}

#[test]
fn copied_scores_are_one_draw() -> TestResult {
    for (mut plan, mut results, gate) in made()? {
        paint(rows_mut(&mut results)?, "current", &BTreeSet::new());
        paint(
            rows_mut(&mut results)?,
            "candidate",
            &task_names(&[0, 1, 2, 3]),
        );
        let repeat = again(&results, &BTreeSet::new());
        let (_, first) = output(call(&plan, &results, &gate, Some(&repeat))?)?;
        let alone = first["old_repeat"]["recovered"].clone();
        assert_eq!(alone["p_value"], json!(1.0 / 81.0));
        assert_eq!(alone["beyond_noise"], json!(true));
        let together = task_names(&[0, 1, 2, 3]);
        let mut groups = Map::new();
        for task in plan
            .get("scenarios")
            .and_then(Value::as_object)
            .ok_or_else(|| failure("missing scenarios"))?
            .keys()
        {
            let group = if together.contains(task) {
                "one".to_owned()
            } else {
                task.clone()
            };
            groups.insert(task.clone(), Value::from(group));
        }
        put(&mut plan, "/groups", Value::Object(groups))?;
        let (_, second) = output(call(&plan, &results, &gate, Some(&repeat))?)?;
        let mut expected = alone;
        {
            let object = object_mut(&mut expected)?;
            object.insert("p_value".to_owned(), json!(1.0 / 3.0));
            object.insert("beyond_noise".to_owned(), json!(false));
            object.insert("informative_groups".to_owned(), json!(1));
            object.insert("smallest_p_value".to_owned(), json!(1.0 / 3.0));
        }
        assert_eq!(second["old_repeat"]["recovered"], expected);
    }
    Ok(())
}

#[test]
fn grouped_matches_every_relabelling() -> TestResult {
    let mut rng = Rng::new(213);
    for _ in 0..150 {
        let mut groups = BTreeMap::new();
        for group in 0..=rng.below(5) {
            for index in 0..=rng.below(5) {
                groups.insert(format!("g{group}-{index}"), format!("g{group}"));
            }
        }
        let runs = random_runs(&mut rng, &groups);
        let got = grouped_report(&runs, &groups)?;
        for side in ["recovered", "regressed"] {
            let (tails, expected) = by_hand(&runs, &groups, side)?;
            assert_eq!(
                got[side]["p_value"],
                json!(rational_to_f64(&expected)?),
                "{side}"
            );
            let smallest = tails.iter().min().ok_or_else(|| failure("missing tails"))?;
            assert_eq!(
                got[side]["smallest_p_value"],
                json!(rational_to_f64(smallest)?),
                "{side}"
            );
            for tail in &tails {
                let at_most = tails.iter().filter(|other| *other <= tail).count();
                assert!(
                    BigRational::from_integer(BigInt::from(at_most))
                        <= tail * BigRational::from_integer(BigInt::from(tails.len())),
                    "{side}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn groups_of_one_match_the_ungrouped_test() -> TestResult {
    let mut rng = Rng::new(214);
    for _ in 0..100 {
        let groups: BTreeMap<String, String> = (0..=rng.below(30))
            .map(|index| (index.to_string(), index.to_string()))
            .collect();
        let runs = random_runs(&mut rng, &groups);
        let got = grouped_report(&runs, &groups)?;
        let plain = beyond_noise(&runs[0], &runs[1], &runs[2])?;
        let mut stripped = got;
        {
            let object = object_mut(&mut stripped)?;
            for side in ["recovered", "regressed"] {
                let side_object = object
                    .get_mut(side)
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| failure("missing side"))?;
                let _ = side_object.remove("informative_groups");
                let _ = side_object.remove("smallest_p_value");
            }
        }
        assert_eq!(stripped, plain);
    }
    Ok(())
}

#[test]
fn three_groups_are_the_least_that_can_show_a_change() -> TestResult {
    for (count, p) in [
        (0_u64, 1.0),
        (1, 1.0 / 3.0),
        (2, 1.0 / 9.0),
        (3, 1.0 / 27.0),
    ] {
        let group_count = if count == 0 { 1 } else { count };
        let mut groups = BTreeMap::new();
        for group in 0..group_count {
            for index in 0..5 {
                groups.insert(format!("g{group}-{index}"), format!("g{group}"));
            }
        }
        let new = if count == 0 {
            BTreeSet::new()
        } else {
            groups.keys().cloned().collect()
        };
        let runs = [BTreeSet::new(), BTreeSet::new(), new];
        let got = grouped_report(&runs, &groups)?;
        assert_eq!(got["recovered"]["p_value"], json!(p));
        assert_eq!(got["recovered"]["smallest_p_value"], json!(p));
        assert_eq!(got["recovered"]["beyond_noise"], json!(count == 3));
    }
    Ok(())
}

#[test]
fn a_group_counts_by_its_changed_tasks() -> TestResult {
    let mut groups = BTreeMap::new();
    for index in 0..4 {
        groups.insert(index.to_string(), "big".to_owned());
    }
    groups.insert("4".to_owned(), "x".to_owned());
    groups.insert("5".to_owned(), "y".to_owned());
    let split = grouped_report(
        &[
            BTreeSet::new(),
            string_set(&["4", "5"]),
            string_set(&["0", "1", "2", "3"]),
        ],
        &groups,
    )?;
    assert_eq!(split["recovered"]["p_value"], json!(1.0 / 3.0));
    let groups: BTreeMap<String, String> = (0..5)
        .map(|index| (index.to_string(), index.to_string()))
        .collect();
    let noise = grouped_report(
        &[
            string_set(&["3"]),
            string_set(&["4"]),
            string_set(&["0", "1", "2"]),
        ],
        &groups,
    )?;
    assert_eq!(noise["recovered"]["p_value"], json!(51.0 / 243.0));
    Ok(())
}

#[test]
fn groups_change_only_the_two_tests() -> TestResult {
    let more = ["informative_groups", "smallest_p_value"];
    let touched = [
        "p_value",
        "beyond_noise",
        "informative_groups",
        "smallest_p_value",
    ];
    for passed in [
        BTreeSet::new(),
        task_names(&[0]),
        task_names(&[0, 1, 2, 3, 4, 5]),
    ] {
        for (plan, results, gate) in made()? {
            let repeat = again(&results, &passed);
            let mut split = plan.clone();
            let mut groups = Map::new();
            for task in plan
                .get("scenarios")
                .and_then(Value::as_object)
                .ok_or_else(|| failure("missing scenarios"))?
                .keys()
            {
                let index = task
                    .strip_prefix('t')
                    .ok_or_else(|| failure("unexpected task name"))?
                    .parse::<usize>()?;
                let name = if index % 2 == 0 { "a" } else { "b" };
                groups.insert(task.clone(), Value::from(name));
            }
            put(&mut split, "/groups", Value::Object(groups))?;
            let (code, plain) = call(&plan, &results, &gate, None)?;
            let (split_code, split_plain) = call(&split, &results, &gate, None)?;
            let mut plain = plain.ok_or_else(|| failure("missing plain report"))?;
            let mut split_plain = split_plain.ok_or_else(|| failure("missing grouped report"))?;
            assert_ne!(plain["plan_sha256"], split_plain["plan_sha256"]);
            remove_fields(&mut plain, &["plan_sha256"])?;
            remove_fields(&mut split_plain, &["plan_sha256"])?;
            assert_eq!((split_code, split_plain), (code, plain));

            let (code, mut plain) = output(call(&plan, &results, &gate, Some(&repeat))?)?;
            let (split_code, mut split) = output(call(&split, &results, &gate, Some(&repeat))?)?;
            assert_ne!(plain["plan_sha256"], split["plan_sha256"]);
            for side in ["recovered", "regressed"] {
                for field in more {
                    assert!(
                        split["old_repeat"][side].get(field).is_some(),
                        "{side} {field}"
                    );
                    assert!(
                        plain["old_repeat"][side].get(field).is_none(),
                        "{side} {field}"
                    );
                }
                remove_fields(&mut split["old_repeat"][side], &touched)?;
                remove_fields(&mut plain["old_repeat"][side], &["p_value", "beyond_noise"])?;
            }
            remove_fields(&mut plain, &["plan_sha256"])?;
            remove_fields(&mut split, &["plan_sha256"])?;
            assert_eq!((split_code, split), (code, plain));
        }
    }
    Ok(())
}

#[test]
fn missing_scores_stay_unknown_with_groups() -> TestResult {
    for (mut plan, results, gate) in made()? {
        let mut groups = Map::new();
        for task in plan
            .get("scenarios")
            .and_then(Value::as_object)
            .ok_or_else(|| failure("missing scenarios"))?
            .keys()
        {
            groups.insert(task.clone(), Value::from("one"));
        }
        put(&mut plan, "/groups", Value::Object(groups))?;
        let mut repeat = again(&results, &task_names(&[0]));
        put(first_row_mut(&mut repeat)?, "/passed", Value::Null)?;
        let (_, got) = output(call(&plan, &results, &gate, Some(&repeat))?)?;
        assert_eq!(got["old_repeat"]["recovered"], Value::Null);
    }
    Ok(())
}

type GroupEdit = (&'static str, fn(&mut Value) -> TestResult);

#[test]
fn groups_must_cover_the_roster() -> TestResult {
    let edits: [GroupEdit; 6] = [
        ("dropped task", |groups| {
            object_mut(groups)?
                .remove("t0")
                .ok_or_else(|| failure("missing t0"))?;
            Ok(())
        }),
        ("extra task", |groups| {
            object_mut(groups)?.insert("t9".to_owned(), json!("a"));
            Ok(())
        }),
        ("empty group", |groups| put(groups, "/t0", json!(""))),
        ("null group", |groups| put(groups, "/t0", Value::Null)),
        ("group is a list", |groups| put(groups, "/t0", json!(["a"]))),
        ("groups cleared", |groups| {
            object_mut(groups)?.clear();
            Ok(())
        }),
    ];
    for (label, edit) in edits {
        for (plan, results, gate) in made()? {
            let mut plan = plan;
            let mut groups = Map::new();
            for task in plan
                .get("scenarios")
                .and_then(Value::as_object)
                .ok_or_else(|| failure("missing scenarios"))?
                .keys()
            {
                groups.insert(task.clone(), Value::from("a"));
            }
            put(&mut plan, "/groups", Value::Object(groups))?;
            assert_eq!(call(&plan, &results, &gate, None)?.0, 0, "{label}");
            edit(field_mut(&mut plan, "groups")?)?;
            assert_eq!(call(&plan, &results, &gate, None)?.0, 2, "{label}");
        }
    }
    Ok(())
}
