//! Library and command contracts for matched-baseline skill comparison.

#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_gates::{ArtifactType, ConstraintValidator};
use hermes_evolve_pipeline::RunStatus;
use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::ARMS;
use hermes_evolve_verification::skill_gate_report::{ALPHA, CONSTRAINTS, REFUSED};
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
