//! Library and command contracts for the paired budget and quality gate.
//!
//! The panel mirrors the reference test fixture: two models, two tasks per
//! family and two requests per run. Every mutation supplies complete evidence
//! unless the case is specifically about an open receipt or an unscored run.

#![allow(
    clippy::cast_precision_loss,
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{self, File};

use hermes_evolve_verification::budget_quality::{
    MAX_BINOMIAL_N, MAX_FAMILIES, MAX_MODELS, at_most, compare, loss_bound,
};
use hermes_evolve_verification::cli::{CliOutcome, CliTransport, FsTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::util::{MAX_DOCUMENT_BYTES, round_six};
use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Map, Value, json};
use tempfile::tempdir;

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

fn array_field_mut<'a>(value: &'a mut Value, field: &str) -> TestResult<&'a mut Vec<Value>> {
    let field = object_mut(value)?
        .get_mut(field)
        .ok_or_else(|| failure(format!("missing field {field}")))?;
    array_mut(field)
}

fn field_mut<'a>(value: &'a mut Value, field: &str) -> TestResult<&'a mut Value> {
    object_mut(value)?
        .get_mut(field)
        .ok_or_else(|| failure(format!("missing field {field}")))
}

fn first_item_mut(value: &mut Value) -> TestResult<&mut Value> {
    array_mut(value)?
        .first_mut()
        .ok_or_else(|| failure("missing first array item"))
}

fn set_field(value: &mut Value, field: &str, replacement: Value) -> TestResult {
    object_mut(value)?.insert(field.to_owned(), replacement);
    Ok(())
}

fn steady_saving(_model: &str, _family: &str) -> f64 {
    0.4
}

/// Two tasks per family, two requests per run, and a control cost of 0.1 a run.
fn panel_with(
    n: usize,
    saving: impl Fn(&str, &str) -> f64,
    lost: &[&str],
    setup: f64,
    min_saving_pct: i64,
    max_loss_points: i64,
    comparisons: i64,
) -> (Value, Value) {
    let mut families = Map::new();
    for index in 0..n {
        let family = format!("f{index}");
        families.insert(
            family.clone(),
            json!([format!("{family}-a"), format!("{family}-b")]),
        );
    }
    let plan = json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "arms": {"control": null, "candidate": "d".repeat(64)},
        "models": {"m1": "p", "m2": "p"},
        "families": families,
        "learned_from": ["old"],
        "repeats": 1,
        "uses": 100,
        "min_saving_pct": min_saving_pct,
        "max_loss_points": max_loss_points,
        "comparisons": comparisons,
    });
    let mut rows = Vec::new();
    let mut receipts = Vec::new();
    for model in ["m1", "m2"] {
        for family_index in 0..n {
            let family = format!("f{family_index}");
            let tasks = [format!("{family}-a"), format!("{family}-b")];
            for task in &tasks {
                for arm in ["control", "candidate"] {
                    let artifact = if arm == "candidate" {
                        Value::String("d".repeat(64))
                    } else {
                        Value::Null
                    };
                    let discount = if arm == "candidate" {
                        saving(model, &family)
                    } else {
                        0.0
                    };
                    let cost = round_six(0.05 * (1.0 - discount));
                    let ids = [
                        format!("{model}-{arm}-{task}-0"),
                        format!("{model}-{arm}-{task}-1"),
                    ];
                    for id in &ids {
                        receipts.push(json!({
                            "id": id,
                            "model": model,
                            "provider": "p",
                            "arm": arm,
                            "task": task,
                            "repeat": 0,
                            "settled": true,
                            "prompt": 100,
                            "output": 5,
                            "cost": cost,
                        }));
                    }
                    let passed = !(arm == "candidate" && lost.contains(&task.as_str()));
                    rows.push(json!({
                        "model": model,
                        "arm": arm,
                        "task": task,
                        "repeat": 0,
                        "artifact_sha256": artifact,
                        "passed": passed,
                        "requests": ids,
                    }));
                }
            }
        }
    }
    let results = json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "rows": rows,
        "receipts": receipts,
        "setup": [{
            "id": "teach",
            "model": "teacher",
            "provider": "q",
            "settled": true,
            "prompt": 1,
            "output": 1,
            "cost": setup,
        }],
    });
    (plan, results)
}

fn panel() -> (Value, Value) {
    panel_with(12, steady_saving, &[], 0.01, 10, 25, 1)
}

fn invoke_raw(
    plan_raw: &[u8],
    results_raw: &[u8],
    pin: Option<&str>,
    replay: Option<(&str, &[u8])>,
) -> CliOutcome {
    let mut files = BTreeMap::from([
        ("plan.json".to_owned(), plan_raw.to_vec()),
        ("results.json".to_owned(), results_raw.to_vec()),
    ]);
    let pin = pin.map_or_else(|| sha256(plan_raw), ToOwned::to_owned);
    let mut args = vec![
        "budget-quality".to_owned(),
        "results.json".to_owned(),
        "--plan".to_owned(),
        "plan.json".to_owned(),
        "--plan-sha256".to_owned(),
        pin,
    ];
    if let Some((path, bytes)) = replay {
        files.insert(path.to_owned(), bytes.to_vec());
        args.push("--replay".to_owned());
        args.push(path.to_owned());
    }
    run_with_transport(&args, &MemoryTransport::new(files))
}

fn invoke(
    plan: &Value,
    results: &Value,
    pin: Option<&str>,
    replay: Option<(&str, &[u8])>,
) -> TestResult<CliOutcome> {
    let plan_raw = serde_json::to_vec(plan)?;
    let results_raw = serde_json::to_vec(results)?;
    Ok(invoke_raw(&plan_raw, &results_raw, pin, replay))
}

fn report(outcome: &CliOutcome) -> TestResult<Value> {
    Ok(serde_json::from_str(&outcome.stdout)?)
}

fn every_model_has_reason(got: &Value, why: &str) -> TestResult {
    let models = got["models"]
        .as_object()
        .ok_or_else(|| failure("missing model reports"))?;
    assert!(!models.is_empty());
    for verdict in models.values() {
        let reasons = verdict["reasons"]
            .as_array()
            .ok_or_else(|| failure("missing reasons"))?;
        assert!(
            reasons.iter().any(|reason| reason.as_str() == Some(why)),
            "missing reason {why}: {reasons:?}"
        );
    }
    Ok(())
}

fn assert_limit(plan: &Value, results: &Value, why: &str) -> TestResult {
    let outcome = invoke(plan, results, None, None)?;
    assert_eq!(outcome.exit_code, 1, "{}", outcome.stderr);
    every_model_has_reason(&report(&outcome)?, why)
}

#[test]
fn clears_with_real_denominators() -> TestResult {
    let (plan, results) = panel();
    let outcome = invoke(&plan, &results, None, None)?;
    assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
    let got = report(&outcome)?;
    assert_eq!(got["decision"], json!("clears"));
    assert_eq!(got["families"], json!(12));
    assert_eq!(got["tasks"], json!(24));
    let one = &got["models"]["m1"];
    assert_eq!(one["runs"], json!(24));
    assert_eq!(one["passed"], json!({"control": 24, "candidate": 24}));
    let control = one["cost"]["control"]
        .as_f64()
        .ok_or_else(|| failure("missing control cost"))?;
    let candidate = one["cost"]["candidate"]
        .as_f64()
        .ok_or_else(|| failure("missing candidate cost"))?;
    assert!((control - 2.4).abs() < 1e-9, "{control}");
    assert!((candidate - 1.44).abs() < 1e-9, "{candidate}");
    let saving = one["saving_pct_per_solved"]
        .as_f64()
        .ok_or_else(|| failure("missing saving"))?;
    assert!((saving - 40.0).abs() < 1e-9, "{saving}");
    assert_eq!(
        one["saving_pct_without_family"]
            .as_object()
            .map_or(0, Map::len),
        12
    );
    assert_eq!(got["plan_sha256"].as_str().map(str::len), Some(64));
    assert_eq!(got["results_sha256"].as_str().map(str::len), Some(64));
    Ok(())
}

fn mutate_bad_evidence(key: &str, plan: &mut Value, results: &mut Value) -> TestResult {
    match key {
        "planned" => {
            array_field_mut(results, "rows")?
                .pop()
                .ok_or_else(|| failure("missing row"))?;
            let receipts = array_field_mut(results, "receipts")?;
            let length = receipts.len();
            receipts.truncate(length.saturating_sub(2));
        }
        "repeat-row" => {
            let row = array_field_mut(results, "rows")?
                .first()
                .cloned()
                .ok_or_else(|| failure("missing row"))?;
            array_field_mut(results, "rows")?.push(row);
        }
        "missing-receipt" => {
            array_field_mut(results, "receipts")?
                .pop()
                .ok_or_else(|| failure("missing receipt"))?;
        }
        "extra-receipt" => {
            let mut receipt = array_field_mut(results, "receipts")?
                .first()
                .cloned()
                .ok_or_else(|| failure("missing receipt"))?;
            set_field(&mut receipt, "id", json!("x"))?;
            array_field_mut(results, "receipts")?.push(receipt);
        }
        "wrong-cell" => {
            let receipt = first_item_mut(field_mut(results, "receipts")?)?;
            set_field(receipt, "arm", json!("candidate"))?;
        }
        "shared-id" => {
            let id = {
                let receipt = first_item_mut(field_mut(results, "receipts")?)?;
                field_mut(receipt, "id")?.clone()
            };
            let setup = first_item_mut(field_mut(results, "setup")?)?;
            set_field(setup, "id", id)?;
        }
        "wrong-provider" => {
            let receipt = first_item_mut(field_mut(results, "receipts")?)?;
            set_field(receipt, "provider", json!("z"))?;
        }
        "zero-candidate" => {
            let candidate = array_field_mut(results, "receipts")?
                .iter_mut()
                .find(|receipt| receipt["arm"] == json!("candidate"))
                .ok_or_else(|| failure("missing candidate receipt"))?;
            set_field(candidate, "cost", json!(0.0))?;
        }
        "hidden-provider" => {
            let row = first_item_mut(field_mut(results, "rows")?)?;
            set_field(row, "passed", Value::Null)?;
            let receipt = first_item_mut(field_mut(results, "receipts")?)?;
            set_field(receipt, "provider", json!("z"))?;
        }
        "artifact" => {
            let row = first_item_mut(field_mut(results, "rows")?)?;
            set_field(row, "artifact_sha256", json!("e".repeat(64)))?;
        }
        "all-zero" => {
            for receipt in array_field_mut(results, "receipts")? {
                set_field(receipt, "cost", json!(0.0))?;
            }
        }
        "grader" => {
            set_field(results, "grader_sha256", json!("e".repeat(64)))?;
        }
        "learning" => {
            set_field(plan, "learned_from", json!(["f0"]))?;
        }
        "empty-setup" => {
            set_field(results, "setup", json!([]))?;
        }
        "extra-field" => {
            let receipt = first_item_mut(field_mut(results, "receipts")?)?;
            set_field(receipt, "note", json!("x"))?;
        }
        "open-cost" => {
            let receipt = first_item_mut(field_mut(results, "receipts")?)?;
            set_field(receipt, "settled", json!(false))?;
        }
        "bad-repeat" => {
            let row = first_item_mut(field_mut(results, "rows")?)?;
            set_field(row, "repeat", json!("0"))?;
        }
        "duplicate-request" => {
            let first = results["rows"][0]["requests"][0].clone();
            let requests = field_mut(&mut results["rows"][0], "requests")?;
            array_mut(requests)?.push(first);
        }
        "candidate-arm" => {
            set_field(&mut plan["arms"], "candidate", Value::Null)?;
        }
        "extra-plan" => {
            set_field(plan, "note", json!("x"))?;
        }
        "empty-requests" => {
            let row = first_item_mut(field_mut(results, "rows")?)?;
            set_field(row, "requests", json!([]))?;
        }
        "settled-null" => {
            let receipt = first_item_mut(field_mut(results, "receipts")?)?;
            set_field(receipt, "cost", Value::Null)?;
        }
        "negative-cost" => {
            let receipt = first_item_mut(field_mut(results, "receipts")?)?;
            set_field(receipt, "cost", json!(-1))?;
        }
        "unknown-row-field" => {
            let row = first_item_mut(field_mut(results, "rows")?)?;
            set_field(row, "note", json!("x"))?;
        }
        _ => return Err(failure(format!("unknown mutation {key}"))),
    }
    Ok(())
}

#[test]
fn bad_evidence_is_refused() -> TestResult {
    let cases = [
        ("planned", "exactly the planned"),
        ("repeat-row", "unplanned or repeated"),
        ("missing-receipt", "no receipt"),
        ("extra-receipt", "belongs to no run"),
        ("wrong-cell", "another run"),
        ("shared-id", "charged twice"),
        ("wrong-provider", "provider"),
        ("zero-candidate", "no cost"),
        ("hidden-provider", "provider"),
        ("artifact", "another artifact"),
        ("all-zero", "no cost"),
        ("grader", "another grader"),
        ("learning", "used for learning"),
        ("empty-setup", "setup must"),
        ("extra-field", "missing or extra"),
        ("open-cost", "open receipt has a cost"),
        ("bad-repeat", "does not name its run"),
        ("duplicate-request", "must list"),
        ("candidate-arm", "two different arms"),
        ("extra-plan", "missing or extra"),
        ("empty-requests", "must list"),
        ("settled-null", "no cost"),
        ("negative-cost", "invalid reported cost"),
        ("unknown-row-field", "missing or extra"),
    ];
    for (key, why) in cases {
        let (mut plan, mut results) = panel();
        mutate_bad_evidence(key, &mut plan, &mut results)?;
        let outcome = invoke(&plan, &results, None, None)?;
        assert_eq!(outcome.exit_code, 2, "{key}: {}", outcome.stderr);
        assert!(
            outcome.stderr.contains(why),
            "{key}: expected {why:?} in {}",
            outcome.stderr
        );
    }
    Ok(())
}

#[test]
fn incomplete_evidence_shows_no_figures() -> TestResult {
    for key in ["unscored", "open", "open-setup"] {
        let (plan, mut results) = panel();
        match key {
            "unscored" => {
                let row = first_item_mut(field_mut(&mut results, "rows")?)?;
                set_field(row, "passed", Value::Null)?;
            }
            "open" => {
                let receipt = first_item_mut(field_mut(&mut results, "receipts")?)?;
                set_field(receipt, "settled", json!(false))?;
                set_field(receipt, "cost", Value::Null)?;
            }
            "open-setup" => {
                let receipt = first_item_mut(field_mut(&mut results, "setup")?)?;
                set_field(receipt, "settled", json!(false))?;
                set_field(receipt, "cost", Value::Null)?;
            }
            _ => {}
        }
        let outcome = invoke(&plan, &results, None, None)?;
        assert_eq!(outcome.exit_code, 1, "{key}: {}", outcome.stderr);
        let got = report(&outcome)?;
        assert_eq!(got["decision"], json!("unknown"), "{key}");
        assert_eq!(got["models"], Value::Null, "{key}");
    }
    Ok(())
}

#[test]
fn each_limit_holds() -> TestResult {
    let (plan, results) = panel_with(
        12,
        |_, family| {
            if family == "f0" { 0.99 } else { 0.02 }
        },
        &[],
        0.01,
        5,
        25,
        1,
    );
    assert_limit(&plan, &results, "saving depends on one family")?;

    let (plan, results) = panel_with(12, steady_saving, &[], 500.0, 10, 25, 1);
    assert_limit(&plan, &results, "saving per solved run misses the target")?;

    let (plan, results) = panel_with(4, steady_saving, &[], 0.01, 10, 25, 1);
    assert_limit(&plan, &results, "too few families to bound the saving")?;

    let (plan, results) = panel_with(10, steady_saving, &[], 0.01, 10, 25, 1);
    assert_limit(&plan, &results, "too many families may do worse")?;

    let (plan, results) = panel_with(
        20,
        |_, family| {
            let index = family
                .trim_start_matches('f')
                .parse::<usize>()
                .unwrap_or(usize::MAX);
            if index < 8 { 0.8 } else { 0.0 }
        },
        &[],
        0.01,
        10,
        25,
        1,
    );
    assert_limit(&plan, &results, "typical family saving may miss the target")?;

    let (plan, results) = panel_with(40, steady_saving, &["f0-a"], 0.01, 10, 25, 1);
    assert_limit(&plan, &results, "solves fewer runs")?;

    let (plan, results) = panel_with(12, steady_saving, &[], 0.01, 10, 25, 2);
    assert_limit(&plan, &results, "too many families may do worse")?;
    Ok(())
}

#[test]
fn one_good_model_cannot_carry_another() -> TestResult {
    let (plan, results) = panel_with(
        12,
        |model, _| if model == "m1" { 0.9 } else { -0.1 },
        &[],
        0.01,
        10,
        25,
        1,
    );
    let outcome = invoke(&plan, &results, None, None)?;
    assert_eq!(outcome.exit_code, 1, "{}", outcome.stderr);
    let got = report(&outcome)?;
    assert_eq!(got["models"]["m1"]["reasons"], json!([]));
    assert!(
        got["models"]["m2"]["reasons"]
            .as_array()
            .is_some_and(|reasons| !reasons.is_empty())
    );
    Ok(())
}

#[test]
fn loss_bound_is_exact() -> TestResult {
    let alpha = BigRational::new(BigInt::from(1), BigInt::from(20));
    let bound = loss_bound(0, 11, &alpha)?;
    assert!((bound - 23.9).abs() < 1e-12, "{bound}");
    assert_eq!(
        at_most(1, 2, &BigRational::new(BigInt::from(1), BigInt::from(2)))?,
        BigRational::new(BigInt::from(3), BigInt::from(4))
    );
    Ok(())
}

#[test]
fn loss_bound_rejects_alpha_outside_unit_interval() {
    for alpha in [
        BigRational::new(BigInt::from(0), BigInt::from(1)),
        BigRational::new(BigInt::from(-1), BigInt::from(20)),
        BigRational::new(BigInt::from(21), BigInt::from(20)),
        BigRational::new(BigInt::from(1), BigInt::from(1)),
    ] {
        assert!(matches!(
            loss_bound(0, 11, &alpha),
            Err(VerificationError::Value(_))
        ));
    }
}

#[test]
fn replay_and_pin() -> TestResult {
    let (plan, results) = panel();
    let outcome = invoke(&plan, &results, None, None)?;
    assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
    let got = report(&outcome)?;
    let saved = outcome.stdout;
    let replay = invoke(
        &plan,
        &results,
        None,
        Some(("saved.json", saved.as_bytes())),
    )?;
    assert_eq!(replay.exit_code, 0, "{}", replay.stderr);
    assert_eq!(report(&replay)?, got);

    let mut changed = results.clone();
    changed["receipts"][0]["cost"] = json!(0.051);
    let tampered = invoke(
        &plan,
        &changed,
        None,
        Some(("saved.json", saved.as_bytes())),
    )?;
    assert_eq!(tampered.exit_code, 2, "{}", tampered.stderr);
    assert!(
        tampered
            .stderr
            .contains("saved report does not match its inputs")
    );

    let wrong_pin = "0".repeat(64);
    let rejected = invoke(&plan, &results, Some(wrong_pin.as_str()), None)?;
    assert_eq!(rejected.exit_code, 2, "{}", rejected.stderr);
    assert!(rejected.stderr.contains("plan digest mismatch"));
    Ok(())
}

#[cfg(unix)]
#[test]
fn symlinked_inputs_are_refused() -> TestResult {
    use std::os::unix::fs::symlink;

    let dir = tempdir()?;
    let (plan, results) = panel();
    let plan_raw = serde_json::to_vec(&plan)?;
    let results_raw = serde_json::to_vec(&results)?;
    let real_plan = dir.path().join("real-plan.json");
    let real_results = dir.path().join("real-results.json");
    fs::write(&real_plan, &plan_raw)?;
    fs::write(&real_results, &results_raw)?;
    let plan_link = dir.path().join("plan-link.json");
    let results_link = dir.path().join("results-link.json");
    symlink(&real_plan, &plan_link)?;
    symlink(&real_results, &results_link)?;
    let pin = sha256(&plan_raw);

    let linked_plan = vec![
        "budget-quality".to_owned(),
        real_results.display().to_string(),
        "--plan".to_owned(),
        plan_link.display().to_string(),
        "--plan-sha256".to_owned(),
        pin.clone(),
    ];
    let outcome = run_with_transport(&linked_plan, &FsTransport);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(outcome.stderr.contains("symbolic link"));

    let linked_results = vec![
        "budget-quality".to_owned(),
        results_link.display().to_string(),
        "--plan".to_owned(),
        real_plan.display().to_string(),
        "--plan-sha256".to_owned(),
        pin,
    ];
    let outcome = run_with_transport(&linked_results, &FsTransport);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(outcome.stderr.contains("symbolic link"));
    Ok(())
}

#[test]
fn oversized_inputs_are_refused() -> TestResult {
    let dir = tempdir()?;
    let (plan, results) = panel();
    let plan_raw = serde_json::to_vec(&plan)?;
    let results_raw = serde_json::to_vec(&results)?;
    let plan_path = dir.path().join("plan.json");
    let results_path = dir.path().join("results.json");
    fs::write(&plan_path, &plan_raw)?;
    fs::write(&results_path, &results_raw)?;
    let oversized = dir.path().join("oversized.json");
    let file = File::create(&oversized)?;
    file.set_len(MAX_DOCUMENT_BYTES + 1)?;
    let args = vec![
        "budget-quality".to_owned(),
        oversized.display().to_string(),
        "--plan".to_owned(),
        plan_path.display().to_string(),
        "--plan-sha256".to_owned(),
        sha256(&plan_raw),
    ];
    let outcome = run_with_transport(&args, &FsTransport);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(outcome.stderr.contains("file exceeds"));
    Ok(())
}

#[test]
fn decimal_markers_in_raw_receipts_are_refused() -> TestResult {
    let (plan, results) = panel();
    let plan_raw = serde_json::to_vec(&plan)?;

    let mut run_receipts = results.clone();
    run_receipts["receipts"][0]["cost"] = json!({
        "__hermes_evolve_decimal__": "0.03"
    });
    let run_raw = serde_json::to_vec(&run_receipts)?;
    let outcome = invoke_raw(&plan_raw, &run_raw, None, None);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("reserved decimal marker key"),
        "{}",
        outcome.stderr
    );

    let mut setup_receipts = results;
    setup_receipts["setup"][0]["cost"] = json!({
        "__hermes_evolve_decimal__": "0.03"
    });
    let setup_raw = serde_json::to_vec(&setup_receipts)?;
    let outcome = invoke_raw(&plan_raw, &setup_raw, None, None);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("reserved decimal marker key"),
        "{}",
        outcome.stderr
    );
    Ok(())
}

#[test]
fn compare_refuses_spoofed_decimal_markers_in_values() -> TestResult {
    let (plan, results) = panel();
    let report = compare(&plan, &results)?;
    assert_eq!(report["decision"], json!("clears"));

    let (plan, mut results) = panel();
    results["receipts"][0]["cost"] = json!({
        "__hermes_evolve_decimal__": "0.03"
    });
    assert!(matches!(
        compare(&plan, &results),
        Err(VerificationError::Value(_))
    ));

    let (mut plan, results) = panel();
    plan["repeats"] = json!({
        "__hermes_evolve_decimal__": "1"
    });
    assert!(matches!(
        compare(&plan, &results),
        Err(VerificationError::Value(_))
    ));
    Ok(())
}

#[test]
fn high_precision_near_unit_costs_are_accepted() -> TestResult {
    let (plan, results) = panel();
    let plan_raw = serde_json::to_vec(&plan)?;
    let results_raw = serde_json::to_vec(&results)?;
    let results_text = String::from_utf8(results_raw)?;
    let near_unit = format!("0.{}", "9".repeat(2_000));
    let replaced = results_text.replacen("\"cost\":0.05", &format!("\"cost\":{near_unit}"), 1);
    assert_ne!(replaced, results_text);
    let outcome = invoke_raw(&plan_raw, replaced.as_bytes(), None, None);
    assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
    assert_eq!(report(&outcome)?["decision"], json!("clears"));
    Ok(())
}

#[test]
fn family_and_binomial_counts_are_bounded() -> TestResult {
    let mut families = Map::new();
    for index in 0..=MAX_FAMILIES {
        families.insert(format!("f{index}"), json!([format!("f{index}-a")]));
    }
    let (mut plan, results) = panel();
    plan["families"] = Value::Object(families);
    let plan_raw = serde_json::to_vec(&plan)?;
    let results_raw = serde_json::to_vec(&results)?;
    let outcome = invoke_raw(&plan_raw, &results_raw, None, None);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome
            .stderr
            .contains(&format!("more than {MAX_FAMILIES} task families")),
        "{}",
        outcome.stderr
    );

    let probability = BigRational::new(BigInt::from(1), BigInt::from(2));
    let alpha = BigRational::new(BigInt::from(1), BigInt::from(20));
    let over = MAX_BINOMIAL_N + 1;
    assert!(matches!(
        at_most(0, over, &probability),
        Err(VerificationError::Value(_))
    ));
    assert!(matches!(
        loss_bound(0, over, &alpha),
        Err(VerificationError::Value(_))
    ));
    Ok(())
}

#[test]
fn model_counts_are_bounded() -> TestResult {
    let mut models = Map::new();
    for index in 0..=MAX_MODELS {
        models.insert(format!("m{index}"), json!("p"));
    }
    let (mut plan, results) = panel();
    plan["models"] = Value::Object(models);
    let plan_raw = serde_json::to_vec(&plan)?;
    let results_raw = serde_json::to_vec(&results)?;
    let outcome = invoke_raw(&plan_raw, &results_raw, None, None);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains(&format!(
            "models count {} exceeds maximum {MAX_MODELS}",
            MAX_MODELS + 1
        )),
        "{}",
        outcome.stderr
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn symlinked_ancestor_directories_are_refused() -> TestResult {
    use std::os::unix::fs::symlink;

    let dir = tempdir()?;
    let real = dir.path().join("real");
    fs::create_dir(&real)?;
    let (plan, results) = panel();
    let plan_raw = serde_json::to_vec(&plan)?;
    let results_raw = serde_json::to_vec(&results)?;
    let real_plan = real.join("plan.json");
    let real_results = real.join("results.json");
    fs::write(&real_plan, &plan_raw)?;
    fs::write(&real_results, &results_raw)?;
    let linked = dir.path().join("linked");
    symlink(&real, &linked)?;
    let pin = sha256(&plan_raw);
    let linked_plan = linked.join("plan.json");
    let linked_results = linked.join("results.json");

    let linked_plan_args = vec![
        "budget-quality".to_owned(),
        real_results.display().to_string(),
        "--plan".to_owned(),
        linked_plan.display().to_string(),
        "--plan-sha256".to_owned(),
        pin.clone(),
    ];
    let outcome = run_with_transport(&linked_plan_args, &FsTransport);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("symbolic link"),
        "{}",
        outcome.stderr
    );

    let linked_results_args = vec![
        "budget-quality".to_owned(),
        linked_results.display().to_string(),
        "--plan".to_owned(),
        real_plan.display().to_string(),
        "--plan-sha256".to_owned(),
        pin.clone(),
    ];
    let outcome = run_with_transport(&linked_results_args, &FsTransport);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("symbolic link"),
        "{}",
        outcome.stderr
    );

    let baseline = invoke_raw(&plan_raw, &results_raw, None, None);
    assert_eq!(baseline.exit_code, 0, "{}", baseline.stderr);
    let real_saved = real.join("saved.json");
    fs::write(&real_saved, baseline.stdout.as_bytes())?;
    let good_args = vec![
        "budget-quality".to_owned(),
        real_results.display().to_string(),
        "--plan".to_owned(),
        real_plan.display().to_string(),
        "--plan-sha256".to_owned(),
        pin.clone(),
        "--replay".to_owned(),
        real_saved.display().to_string(),
    ];
    let outcome = run_with_transport(&good_args, &FsTransport);
    assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);

    let linked_replay_args = vec![
        "budget-quality".to_owned(),
        real_results.display().to_string(),
        "--plan".to_owned(),
        real_plan.display().to_string(),
        "--plan-sha256".to_owned(),
        pin.clone(),
        "--replay".to_owned(),
        linked.join("saved.json").display().to_string(),
    ];
    let outcome = run_with_transport(&linked_replay_args, &FsTransport);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("symbolic link"),
        "{}",
        outcome.stderr
    );

    let replay_link = dir.path().join("saved-link.json");
    symlink(&real_saved, &replay_link)?;
    let linked_replay_file_args = vec![
        "budget-quality".to_owned(),
        real_results.display().to_string(),
        "--plan".to_owned(),
        real_plan.display().to_string(),
        "--plan-sha256".to_owned(),
        pin,
        "--replay".to_owned(),
        replay_link.display().to_string(),
    ];
    let outcome = run_with_transport(&linked_replay_file_args, &FsTransport);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("symbolic link"),
        "{}",
        outcome.stderr
    );
    Ok(())
}

#[test]
fn replay_strips_python_only_boundary_whitespace() -> TestResult {
    let (plan, results) = panel();
    let baseline = invoke(&plan, &results, None, None)?;
    assert_eq!(baseline.exit_code, 0, "{}", baseline.stderr);
    let padded = format!("\u{001e}\u{001f}{}\u{001e}\u{001f}", baseline.stdout);
    let replay = invoke(
        &plan,
        &results,
        None,
        Some(("saved.json", padded.as_bytes())),
    )?;
    assert_eq!(replay.exit_code, 0, "{}", replay.stderr);
    assert_eq!(report(&replay)?, report(&baseline)?);
    Ok(())
}

#[test]
fn malformed_settled_evidence_fails_closed_before_unknown() -> TestResult {
    let (plan, mut results) = panel();
    {
        let row = first_item_mut(field_mut(&mut results, "rows")?)?;
        set_field(row, "passed", Value::Null)?;
    }
    let id = results["receipts"][0]["id"].clone();
    let setup = first_item_mut(field_mut(&mut results, "setup")?)?;
    set_field(setup, "id", id)?;
    let outcome = invoke(&plan, &results, None, None)?;
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("charged twice"),
        "{}",
        outcome.stderr
    );

    let (plan, mut results) = panel();
    {
        let row = first_item_mut(field_mut(&mut results, "rows")?)?;
        set_field(row, "passed", Value::Null)?;
    }
    let receipt = first_item_mut(field_mut(&mut results, "receipts")?)?;
    set_field(receipt, "cost", Value::Null)?;
    let outcome = invoke(&plan, &results, None, None)?;
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("a settled receipt reports no cost"),
        "{}",
        outcome.stderr
    );
    Ok(())
}

#[test]
fn nonpositive_or_imprecise_settled_costs_fail_before_unknown() -> TestResult {
    let (plan, mut results) = panel();
    {
        let rows = array_field_mut(&mut results, "rows")?;
        let row = rows
            .get_mut(1)
            .ok_or_else(|| failure("missing second row"))?;
        set_field(row, "passed", Value::Null)?;
    }
    let plan_raw = serde_json::to_vec(&plan)?;
    let results_text = String::from_utf8(serde_json::to_vec(&results)?)?;
    for (replacement, why) in [
        ("-1", "invalid reported cost"),
        ("0.0", "a settled receipt reports no cost"),
        ("1e-1001", "invalid reported cost"),
    ] {
        let replaced =
            results_text.replacen("\"cost\":0.05", &format!("\"cost\":{replacement}"), 1);
        assert_ne!(replaced, results_text);
        let outcome = invoke_raw(&plan_raw, replaced.as_bytes(), None, None);
        assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
        assert!(outcome.stderr.contains(why), "{}", outcome.stderr);
    }
    Ok(())
}

#[test]
fn nonfinite_settled_costs_fail_before_unknown() -> TestResult {
    let (plan, mut results) = panel();
    {
        let rows = array_field_mut(&mut results, "rows")?;
        let row = rows
            .get_mut(1)
            .ok_or_else(|| failure("missing second row"))?;
        set_field(row, "passed", Value::Null)?;
    }
    let plan_raw = serde_json::to_vec(&plan)?;
    let results_text = String::from_utf8(serde_json::to_vec(&results)?)?;
    for replacement in ["1e309", "1.8e308"] {
        let replaced =
            results_text.replacen("\"cost\":0.05", &format!("\"cost\":{replacement}"), 1);
        assert_ne!(replaced, results_text);
        let outcome = invoke_raw(&plan_raw, replaced.as_bytes(), None, None);
        assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
        assert!(
            outcome.stderr.contains("invalid reported cost"),
            "{}",
            outcome.stderr
        );
    }
    Ok(())
}

#[test]
fn nonfinite_duplicate_and_malformed_documents_are_refused() -> TestResult {
    let (plan, results) = panel();
    let plan_raw = serde_json::to_string(&plan)?;
    let results_raw = serde_json::to_string(&results)?;
    let nan_plan = plan_raw.replacen("\"uses\":100", "\"uses\":NaN", 1);
    let duplicate_plan = plan_raw.replacen("\"uses\":100", "\"uses\":100,\"uses\":100", 1);
    let infinite_cost = results_raw.replacen("\"cost\":0.05", "\"cost\":Infinity", 1);
    let negative_cost = results_raw.replacen("\"cost\":0.05", "\"cost\":-1", 1);
    assert_ne!(nan_plan, plan_raw);
    assert_ne!(duplicate_plan, plan_raw);
    assert_ne!(infinite_cost, results_raw);
    assert_ne!(negative_cost, results_raw);

    for (plan_text, results_text) in [
        (nan_plan.as_str(), results_raw.as_str()),
        (duplicate_plan.as_str(), results_raw.as_str()),
        (plan_raw.as_str(), infinite_cost.as_str()),
    ] {
        let outcome = invoke_raw(plan_text.as_bytes(), results_text.as_bytes(), None, None);
        assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
        assert!(outcome.stderr.contains("integrity failure"));
    }

    let outcome = invoke_raw(plan_raw.as_bytes(), negative_cost.as_bytes(), None, None);
    assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
    assert!(outcome.stderr.contains("invalid reported cost"));

    let malformed = invoke_raw(plan_raw.as_bytes(), b"{", None, None);
    assert_eq!(malformed.exit_code, 2, "{}", malformed.stderr);
    assert!(malformed.stderr.contains("integrity failure"));
    Ok(())
}
