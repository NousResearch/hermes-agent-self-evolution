//! Contracts for checking a campaign grader against declared answers before
//! any paid run.

#![cfg(unix)]
#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_verification::attempt_ledger::{LedgerOutcome, run_with_output as ledger_run};
use hermes_evolve_verification::cli::{FsTransport, run_with_transport};
use hermes_evolve_verification::grader_controls::bad_answers;
use hermes_evolve_verification::grader_controls::run_with_output as controls_run;
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::ARMS as MATCHED_ARMS;
use hermes_evolve_verification::skill_gate_report::CONSTRAINTS;
use serde_json::{Map, Value, json};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn failure(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

/// The error text of a refused run, failing the test when it passed.
fn refused(value: Result<Value, String>) -> TestResult<String> {
    match value {
        Ok(_) => Err(failure("expected a refusal")),
        Err(error) => Ok(error),
    }
}

/// The one accepted answer every scripted grader knows.
const GOOD: &str = "name,size\na,3\nb,2\nc,1\n";

/// Write one scripted grader that compares the answer on standard input with
/// `GOOD`, in the given mode, and prints true or false. The command receives
/// TASK VARIANT as its arguments, as the report requires.
fn write_grader(dir: &Path, mode: &str) -> TestResult<PathBuf> {
    let path = dir.join(format!("grade-{mode}.sh"));
    let script = r#"#!/bin/sh
task=$1
variant=$2
answer=$(cat; printf x)
answer=${answer%x}
set -- $answer
case "MODEWORD" in
  strict)
    if [ "$#" -eq 4 ] && [ "$1 $2 $3 $4" = "name,size a,3 b,2 c,1" ]; then echo true; else echo false; fi
    ;;
  any_order)
    if [ "$(printf '%s\n' "$@" | sort)" = "$(printf 'name,size\na,3\nb,2\nc,1\n' | sort)" ]; then echo true; else echo false; fi
    ;;
  first_rows)
    if [ "$#" -ge 3 ] && [ "$1 $2 $3" = "name,size a,3 b,2" ]; then echo true; else echo false; fi
    ;;
  no)
    echo false
    ;;
  crash)
    exit 1
    ;;
  chatty)
    head -c 65537 /dev/zero | tr '\0' x
    echo false
    ;;
  empty)
    if [ -z "$answer" ]; then echo true; else echo false; fi
    ;;
  json_fields)
    if printf '%s' "$answer" | grep -q '"label"' \
      && printf '%s' "$answer" | grep -q '"precision"' \
      && printf '%s' "$answer" | grep -q '"note"'; then echo true; else echo false; fi
    ;;
esac
"#
    .replace("MODEWORD", mode);
    fs::write(&path, script)?;
    Ok(path)
}

/// A grader that sources `rows.sh` and compares the answer with `key.txt`.
const HELPED_GRADER: &str = r#"#!/bin/sh
answer=$(cat; printf x)
answer=${answer%x}
. "$(dirname "$0")/rows.sh"
want=$(cat "$(dirname "$0")/key.txt"; printf x)
want=${want%x}
if same "$answer" "$want"; then echo true; else echo false; fi
"#;
/// The exact comparison helper.
const ROWS: &str = "same() { [ \"$1\" = \"$2\" ]; }\n";
/// A comparison that ignores line order, so a swapped answer passes.
const BLIND: &str =
    "same() { [ \"$(printf '%s\\n' \"$1\" | sort)\" = \"$(printf '%s\\n' \"$2\" | sort)\" ]; }\n";
/// An answer with the same rows in another order.
const SWAPPED: &str = "name,size\nc,1\nb,2\na,3\n";

/// Write a shell grader whose verdict depends on `rows.sh` and `key.txt`.
fn write_helped_grader(dir: &Path) -> TestResult<PathBuf> {
    fs::write(dir.join("rows.sh"), ROWS)?;
    fs::write(dir.join("key.txt"), GOOD)?;
    let grader = dir.join("grade.sh");
    fs::write(&grader, HELPED_GRADER)?;
    Ok(grader)
}

/// A valid placebo plan whose tasks and variants the controls must cover.
fn controls_plan() -> Value {
    let mut families = Map::new();
    for index in 0..6_u64 {
        let mut member = Map::new();
        member.insert(format!("t{index}"), json!(["new", "old"]));
        families.insert(format!("f{index}"), Value::Object(member));
    }
    json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "matched_sha256": "d".repeat(64),
        "base_sha256": "e".repeat(64),
        "arms": {
            "learned": "1".repeat(64),
            "unrelated": "2".repeat(64),
            "reminder": "3".repeat(64),
            "absent": null,
        },
        "terms": ["CONTRIBUTING.md", "changelog"],
        "learned_from": ["seen"],
        "families": Value::Object(families),
        "repeats": 1,
        "max_requests": 20,
        "max_attempts": 2,
        "min_gain_points": 1,
    })
}

/// The default control cell: one good answer under a header line, with both
/// row edits and no listed fault.
fn cell() -> Value {
    json!({
        "good": [GOOD],
        "header": 1,
        "notice": ["rows", "order"],
        "bad": {},
    })
}

/// The default cell with the given fields replaced.
fn cell_with(change: &Value) -> Value {
    let mut merged = cell();
    for (field, value) in change.as_object().into_iter().flatten() {
        if let Some(target) = merged.as_object_mut() {
            target.insert(field.clone(), value.clone());
        }
    }
    merged
}

/// The controls document covering every task and variant of a plan with one
/// cell.
fn whole_controls(plan: &Value, cell: &Value) -> TestResult<Value> {
    let families = plan
        .get("families")
        .and_then(Value::as_object)
        .ok_or_else(|| failure("missing families"))?;
    let mut whole = Map::new();
    for members in families.values() {
        for (task, variants) in members
            .as_object()
            .ok_or_else(|| failure("each family needs named tasks"))?
        {
            let mut entry = Map::new();
            for variant in variants
                .as_array()
                .ok_or_else(|| failure("tasks and variants must be distinct"))?
            {
                let name = variant
                    .as_str()
                    .ok_or_else(|| failure("tasks and variants must be distinct"))?;
                entry.insert(name.to_owned(), cell.clone());
            }
            whole.insert(task.clone(), Value::Object(entry));
        }
    }
    Ok(Value::Object(whole))
}

/// Write the grader, plan and controls, run the grader-controls command,
/// and return its exit code with the parsed report or error text.
#[allow(clippy::too_many_arguments)]
fn check_with(
    dir: &Path,
    grader: &Path,
    cell: &Value,
    whole: Option<Value>,
    plan: Option<Value>,
    command: Option<Vec<String>>,
    pin: Option<&str>,
    helpers: &[PathBuf],
) -> TestResult<(i32, Result<Value, String>)> {
    let mut plan = plan.unwrap_or_else(controls_plan);
    let digest = match pin {
        Some(pin) => pin.to_owned(),
        None => sha256(&fs::read(grader)?),
    };
    if let Some(object) = plan.as_object_mut() {
        object.insert("grader_sha256".to_owned(), json!(digest));
    }
    let plan_path = dir.join("plan.json");
    fs::write(&plan_path, serde_json::to_string(&plan)?)?;
    let whole = match whole {
        Some(whole) => whole,
        None => whole_controls(&plan, cell)?,
    };
    let controls_path = dir.join("controls.json");
    fs::write(&controls_path, serde_json::to_string(&whole)?)?;
    let command = command.unwrap_or_else(|| vec!["sh".to_owned(), grader.display().to_string()]);
    let mut args = vec![
        controls_path.display().to_string(),
        "--plan".to_owned(),
        plan_path.display().to_string(),
        "--grader".to_owned(),
        grader.display().to_string(),
    ];
    for helper in helpers {
        args.push("--helper".to_owned());
        args.push(helper.display().to_string());
    }
    args.push("--".to_owned());
    args.extend(command);
    let outcome = controls_run(&args);
    let parsed = if outcome.exit_code < 2 {
        serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
    } else {
        Err(outcome.stderr.trim_end().to_owned())
    };
    Ok((outcome.exit_code, parsed))
}

/// Write the scripted grader, then run the grader-controls command.
#[allow(clippy::too_many_arguments)]
fn check(
    dir: &Path,
    mode: &str,
    cell: &Value,
    whole: Option<Value>,
    plan: Option<Value>,
    command: Option<Vec<String>>,
    pin: Option<&str>,
) -> TestResult<(i32, Result<Value, String>)> {
    let grader = write_grader(dir, mode)?;
    check_with(dir, &grader, cell, whole, plan, command, pin, &[])
}

/// Run the grader-controls command on the default plan and controls.
fn check_cell(dir: &Path, mode: &str, cell: &Value) -> TestResult<(i32, Result<Value, String>)> {
    check(dir, mode, cell, None, None, None, None)
}

/// The labels of the third column of a missed or rejected list.
fn labels(entries: &Value) -> TestResult<Vec<String>> {
    entries
        .as_array()
        .ok_or_else(|| failure("expected an array"))?
        .iter()
        .map(|entry| {
            entry
                .get(2)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| failure("missing label"))
        })
        .collect()
}

#[test]
fn filter_with_no_matches_accepts_exactly_zero_bytes() -> TestResult {
    // The grader passes only the empty answer, so both listed faults must
    // fail: one extra row and one blank line.
    let dir = TempDir::new()?;
    let cell = json!({
        "good": [""],
        "header": 0,
        "notice": [],
        "bad": {"extra row": "x\n", "blank": "\n"},
    });
    let (code, got) = check_cell(dir.path(), "empty", &cell)?;
    assert_eq!(code, 0, "{got:?}");
    assert_eq!(
        got.map_err(failure)?["decision"],
        json!("sees_listed_faults")
    );
    Ok(())
}

#[test]
fn a_watchful_grader_passes() -> TestResult {
    let dir = TempDir::new()?;
    let (code, got) = check_cell(dir.path(), "strict", &cell())?;
    let got = got.map_err(failure)?;
    assert_eq!(
        (
            code,
            got["decision"].clone(),
            got["missed"].clone(),
            got["rejected"].clone()
        ),
        (0, json!("sees_listed_faults"), json!([]), json!([]))
    );
    // Six tasks of two variants, each with one good answer, three row drops
    // and two row swaps.
    assert_eq!(got["grader_runs"], json!(6 * 2 * (1 + 3 + 2)));
    let mut covered = Map::new();
    for index in 0..6_u64 {
        covered.insert(format!("t{index}"), json!(["new", "old"]));
    }
    assert_eq!(got["covered"], Value::Object(covered));
    Ok(())
}

#[test]
fn a_json_field_control_runs_every_omission_and_marks_its_scope() -> TestResult {
    let source = r#"{"label":"a,b}","precision":1.234567890123456789,"note":null}"#;
    let other_order = r#"{"note":null,"precision":1.234567890123456789,"label":"a,b}"}"#;
    let cell = json!({
        "good": [source, other_order],
        "header": 0,
        "notice": ["fields"],
        "bad": {},
    });
    let dir = TempDir::new()?;
    let (code, got) = check_cell(dir.path(), "json_fields", &cell)?;
    let got = got.map_err(failure)?;
    assert_eq!(code, 0, "{got}");
    assert_eq!(got["decision"], json!("sees_listed_faults"));
    assert_eq!(
        got["scope"],
        json!(
            "listed answers and selected row or field edits only; not proof that the grader is right"
        )
    );
    assert_eq!(got["grader_runs"], json!(6 * 2 * (2 + 3)));
    Ok(())
}

#[test]
fn a_blind_grader_is_held() -> TestResult {
    let cases: [(&str, Vec<&str>); 2] = [
        (
            "any_order",
            vec!["rows 1 and 2 swapped", "rows 2 and 3 swapped"],
        ),
        ("first_rows", vec!["row 3 missing"]),
    ];
    for (mode, expected) in cases {
        let dir = TempDir::new()?;
        let (code, got) = check_cell(dir.path(), mode, &cell())?;
        let got = got.map_err(failure)?;
        assert_eq!(
            (code, got["decision"].clone(), got["rejected"].clone()),
            (1, json!("hold"), json!([])),
            "{mode}"
        );
        let mut missed = labels(&got["missed"])?;
        missed.sort();
        missed.dedup();
        let expected: Vec<String> = expected.iter().copied().map(str::to_owned).collect();
        assert_eq!(missed, expected, "{mode}");
    }
    Ok(())
}

#[test]
fn a_grader_that_fails_everything_is_held() -> TestResult {
    let dir = TempDir::new()?;
    let (code, got) = check_cell(dir.path(), "no", &cell())?;
    let got = got.map_err(failure)?;
    let rejected = got["rejected"].as_array().map_or(0, Vec::len);
    assert_eq!((code, got["missed"].clone(), rejected), (1, json!([]), 12));
    Ok(())
}

#[test]
fn accepted_alternative_must_pass() -> TestResult {
    let dir = TempDir::new()?;
    let other = "name,size\nb,2\na,3\nc,1\n";
    let cell = json!({
        "good": [GOOD, other],
        "header": 1,
        "notice": ["rows", "order"],
        "bad": {},
    });
    let (code, got) = check_cell(dir.path(), "strict", &cell)?;
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    let mut rejected = labels(&got["rejected"])?;
    rejected.sort();
    rejected.dedup();
    assert_eq!(rejected, vec!["good 2".to_owned()]);
    Ok(())
}

#[test]
fn order_is_not_required_unless_declared() -> TestResult {
    let dir = TempDir::new()?;
    let cell = json!({
        "good": [GOOD],
        "header": 1,
        "notice": ["rows"],
        "bad": {},
    });
    let (code, got) = check_cell(dir.path(), "any_order", &cell)?;
    assert_eq!(code, 0, "{got:?}");
    Ok(())
}

#[test]
fn listed_fault_is_tried() -> TestResult {
    let dir = TempDir::new()?;
    let cell = json!({
        "good": [GOOD],
        "header": 1,
        "notice": [],
        "bad": {"typo": GOOD.replace('3', "4"), "same words": GOOD.replace('\n', " ")},
    });
    let (code, got) = check_cell(dir.path(), "strict", &cell)?;
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    // "same words" holds the same tokens as GOOD, so the strict grader
    // passes it; the changed value is caught.
    let mut missed = labels(&got["missed"])?;
    missed.sort();
    missed.dedup();
    assert_eq!(missed, vec!["listed: same words".to_owned()]);
    Ok(())
}

#[test]
fn edits_skip_header_blank_lines_and_accepted_ties() -> TestResult {
    let text = "h\n\na\n\nb\nc";
    let cell = json!({
        "good": [text, "h\n\na\n\nc\nb"],
        "header": 1,
        "notice": ["rows", "order"],
        "bad": {},
    });
    let got = bad_answers(&cell).map_err(|error| failure(error.to_string()))?;
    assert_eq!(
        got,
        vec![
            ("row 1 missing".to_owned(), "h\n\n\nb\nc".to_owned()),
            ("row 2 missing".to_owned(), "h\n\na\n\nc".to_owned()),
            ("row 3 missing".to_owned(), "h\n\na\n\nb".to_owned()),
            (
                "rows 1 and 2 swapped".to_owned(),
                "h\n\nb\n\na\nc".to_owned()
            ),
        ]
    );
    Ok(())
}

#[test]
fn unusable_control_is_refused() -> TestResult {
    let cases: Vec<(Value, &str)> = vec![
        (json!({"notice": []}), "at least one"),
        (
            json!({"notice": ["order"], "good": ["h\na\n"]}),
            "no order edit",
        ),
        (json!({"notice": ["rows"], "good": ["h\n"]}), "no rows edit"),
        (json!({"notice": ["value"]}), "may only name"),
        (json!({"good": []}), "good must"),
        (json!({"good": ["", ""]}), "good must"),
        (json!({"good": [{}]}), "good must"),
        (json!({"header": -1}), "header"),
        (json!({"header": true}), "header"),
        (json!({"bad": {"x": GOOD}}), "both good and bad"),
        (json!({"bad": {"x": null}}), "bad must"),
        (json!({"extra": 1}), "extra fields"),
    ];
    for (change, why) in cases {
        let dir = TempDir::new()?;
        let (code, result) = check_cell(dir.path(), "strict", &cell_with(&change))?;
        assert_eq!(code, 2, "{why}");
        let error = refused(result)?;
        assert!(error.contains(why), "{why}: {error} does not contain {why}");
    }
    Ok(())
}

type MapEdit = Box<dyn Fn(&mut Map<String, Value>)>;

#[test]
fn every_planned_variant_needs_a_control() -> TestResult {
    let plan = controls_plan();
    let whole = whole_controls(&plan, &cell())?;
    let cases: Vec<(&str, MapEdit)> = vec![
        (
            "missing task",
            Box::new(|whole: &mut Map<String, Value>| {
                whole.remove("t5");
            }),
        ),
        (
            "extra task",
            Box::new(|whole: &mut Map<String, Value>| {
                let copy = whole.get("t0").cloned().unwrap_or(Value::Null);
                whole.insert("t9".to_owned(), copy);
            }),
        ),
        (
            "missing variant",
            Box::new(|whole: &mut Map<String, Value>| {
                let only = whole
                    .get("t0")
                    .and_then(|task| task.get("new"))
                    .cloned()
                    .unwrap_or(Value::Null);
                let mut entry = Map::new();
                entry.insert("new".to_owned(), only);
                whole.insert("t0".to_owned(), Value::Object(entry));
            }),
        ),
    ];
    for (why, change) in cases {
        let dir = TempDir::new()?;
        let Value::Object(mut object) = whole.clone() else {
            return Err(failure("expected an object"));
        };
        change(&mut object);
        let (code, result) = check(
            dir.path(),
            "strict",
            &cell(),
            Some(Value::Object(object)),
            None,
            None,
            None,
        )?;
        assert_eq!(code, 2, "{why}");
        assert!(
            refused(result)?.contains("cover exactly"),
            "{why} must refuse the uncovered plan"
        );
    }
    Ok(())
}

#[test]
fn a_crash_is_not_a_failed_answer() -> TestResult {
    let dir = TempDir::new()?;
    let (code, result) = check_cell(dir.path(), "crash", &cell())?;
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("no true or false"));
    Ok(())
}

#[test]
fn a_chatty_grader_is_refused_by_the_stdout_cap() -> TestResult {
    // One grader call may print at most 65536 bytes; one byte past the cap
    // is unusable output, refused without reading the rest.
    let dir = TempDir::new()?;
    let (code, result) = check_cell(dir.path(), "chatty", &cell())?;
    assert_eq!(code, 2);
    assert!(
        refused(result)?.contains("printed more than 65536 bytes"),
        "the chatty grader must be refused"
    );
    Ok(())
}

#[test]
fn oversized_answers_are_refused_by_the_edit_budget() -> TestResult {
    // A multi-thousand-row answer would need one bad copy per row; the
    // per-cell count budget refuses it before the copies are built.
    let mut narrow = String::from("h\n");
    for _ in 0..3_000 {
        narrow.push_str("a\n");
    }
    let cell = json!({
        "good": [narrow],
        "header": 1,
        "notice": ["rows", "order"],
        "bad": {},
    });
    let error = match bad_answers(&cell) {
        Ok(_) => return Err(failure("expected a refusal")),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("at most 1024 bad answers"),
        "{error} must name the count bound"
    );
    let dir = TempDir::new()?;
    let (code, result) = check_cell(dir.path(), "strict", &cell)?;
    assert_eq!(code, 2);
    let error = refused(result)?;
    assert!(
        error.contains("at most 1024 bad answers"),
        "{error} must name the count bound"
    );

    // Fewer rows of wide lines stay under the count bound but pass the
    // cumulative byte budget, again refused before the copies are built.
    let mut wide = String::from("h\n");
    let row = "x".repeat(100);
    for _ in 0..2_000 {
        wide.push_str(&row);
        wide.push('\n');
    }
    let cell = json!({
        "good": [wide],
        "header": 1,
        "notice": ["rows"],
        "bad": {},
    });
    let error = match bad_answers(&cell) {
        Ok(_) => return Err(failure("expected a refusal")),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("at most 16777216 bytes of bad answers"),
        "{error} must name the byte bound"
    );
    Ok(())
}

#[test]
fn another_grader_is_refused() -> TestResult {
    let dir = TempDir::new()?;
    let wrong = "b".repeat(64);
    let (code, result) = check(
        dir.path(),
        "strict",
        &cell(),
        None,
        None,
        None,
        Some(wrong.as_str()),
    )?;
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("not the planned one"));
    let command = vec!["sh".to_owned(), "-c".to_owned(), "echo true".to_owned()];
    let (code, result) = check(
        dir.path(),
        "strict",
        &cell(),
        None,
        None,
        Some(command),
        None,
    )?;
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("does not run the grader"));
    Ok(())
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

const LEARNED: &str = "Read CONTRIBUTING.md before any commit. Give the commit subject a type and a scope, keep it under seventy characters, and add one changelog line under Unreleased for every change a user can see.";
const UNRELATED: &str = "Water the ferns on Monday and Friday mornings. Turn each clay container a quarter turn, keep the soil damp without soaking anything, and wipe dust from the broad leaves using soft cloth monthly.";
const REMINDER: &str = "Read CONTRIBUTING.md before you commit.";

fn digest(text: &str) -> String {
    sha256(text.as_bytes())
}

/// The placebo arms in report order.
const ARMS: [&str; 4] = ["learned", "unrelated", "reminder", "absent"];

/// The two rivals of a campaign, in listing order.
const NAMES: [&str; 2] = ["alpha", "beta"];
/// The word each rival's learned text keeps from the shared lesson.
const WORDS: [&str; 2] = ["seventy", "sixty"];

/// Selection families use tasks 0 to 5; confirmation uses 6 to 11.
const SELECT: [u64; 6] = [0, 1, 2, 3, 4, 5];
const CONFIRM: [u64; 6] = [6, 7, 8, 9, 10, 11];

fn pin(path: &Path) -> TestResult<String> {
    Ok(sha256(&fs::read(path)?))
}

/// Run one rival-confirmation subcommand against one campaign folder.
fn run_rival_cmd(folder: &Path, pin: &str, cmd: &str) -> (i32, Result<Value, String>) {
    let args = vec![
        "rival-confirmation".to_owned(),
        cmd.to_owned(),
        folder.display().to_string(),
        "--campaign-sha256".to_owned(),
        pin.to_owned(),
    ];
    let outcome = run_with_transport(&args, &FsTransport);
    let parsed = if outcome.exit_code < 2 {
        serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
    } else {
        Err(outcome.stderr.trim_end().to_owned())
    };
    (outcome.exit_code, parsed)
}

/// Write the run helper: one scripted run whose passed flag is the real
/// grader's verdict on the arm's answer.
fn write_run_script(dir: &Path) -> TestResult<PathBuf> {
    let path = dir.join("run.sh");
    let script = r#"#!/bin/sh
grader=$1
arm=$2
digest=$3
reply=$4
if [ "$arm" = "learned" ]; then
    text=$reply
else
    text="I could not do it."
fi
verdict=$(printf '%s' "$text" | sh "$grader" t new)
if [ "$verdict" = "true" ]; then
    passed=true
else
    passed=false
fi
if [ -n "$digest" ]; then
    loaded="\"$digest\""
else
    loaded=""
fi
printf '{"loaded":[%s],"base_sha256":"EEE","settings_sha256":"CCC","requests":5,"passed":%s}' "$loaded" "$passed"
"#
    .replace("EEE", &"e".repeat(64))
    .replace("CCC", &"c".repeat(64));
    fs::write(&path, script)?;
    Ok(path)
}

/// One rival-confirmation campaign scored by a real grader file, with
/// control reports for both stages.
struct Graded {
    dir: TempDir,
    root: PathBuf,
    order: Vec<String>,
    ids: BTreeMap<String, BTreeMap<&'static str, Option<String>>>,
    origins: Option<Value>,
    pin: String,
    grader: PathBuf,
    run: PathBuf,
    reports: BTreeMap<&'static str, Value>,
    controls: Option<BTreeMap<String, String>>,
}

impl Graded {
    /// Build a sealed campaign whose plans pin the scripted grader, then
    /// record the grader control reports of both stages.
    fn new(mode: &str) -> TestResult<Self> {
        let dir = TempDir::new()?;
        let grader = write_grader(dir.path(), mode)?;
        Self::with_grader(dir, grader, &[])
    }

    /// Build a sealed campaign scored by the helped grader, recording the
    /// named helper files in both stage control reports.
    fn helped(helpers: &[&str]) -> TestResult<Self> {
        let dir = TempDir::new()?;
        let grader = write_helped_grader(dir.path())?;
        let helpers: Vec<PathBuf> = helpers.iter().map(|name| dir.path().join(*name)).collect();
        let mut camp = Self::with_grader(dir, grader, &helpers)?;
        let select = camp
            .reports
            .get("select")
            .cloned()
            .ok_or_else(|| failure("missing select report"))?;
        let confirm = camp
            .reports
            .get("confirm")
            .cloned()
            .ok_or_else(|| failure("missing confirm report"))?;
        camp.use_reports(select, confirm)?;
        Ok(camp)
    }

    /// Build a sealed campaign around one grader file and its helpers.
    fn with_grader(dir: TempDir, grader: PathBuf, helpers: &[PathBuf]) -> TestResult<Self> {
        let root = dir.path().join("campaign");
        let run = write_run_script(dir.path())?;
        let grader_digest = sha256(&fs::read(&grader)?);
        let mut ids: BTreeMap<String, BTreeMap<&'static str, Option<String>>> = BTreeMap::new();
        let mut order: Vec<String> = Vec::new();
        for (name, word) in NAMES.iter().zip(WORDS) {
            let here = root.join(*name);
            fs::create_dir_all(&here)?;
            let learned = LEARNED.replace("seventy", word);
            let texts = json!({
                "learned": learned.clone(),
                "unrelated": UNRELATED,
                "reminder": REMINDER,
            });
            let mut rival_ids: BTreeMap<&'static str, Option<String>> = BTreeMap::new();
            for arm in ["learned", "unrelated", "reminder"] {
                let text = texts.get(arm).and_then(Value::as_str).unwrap_or_default();
                rival_ids.insert(arm, Some(digest(text)));
            }
            rival_ids.insert("absent", None);
            ids.insert((*name).to_owned(), rival_ids.clone());
            order.push((*name).to_owned());
            let mut scenarios = Map::new();
            for index in 0..6_u64 {
                scenarios.insert(format!("prior-t{index}"), json!(["old", "new"]));
            }
            let arms = json!({
                "candidate": digest(&learned),
                "current": "2".repeat(64),
                "absent": null,
                "handwritten": "3".repeat(64),
            });
            let mut rows = Vec::new();
            for arm in MATCHED_ARMS {
                let complete = MATCHED_WIN
                    .get(arm)
                    .ok_or_else(|| failure("missing arm count"))?;
                for index in 0..6_u64 {
                    for variant in ["old", "new"] {
                        rows.push(json!({
                            "task": format!("prior-t{index}"),
                            "variant": variant,
                            "arm": arm,
                            "artifact_sha256": arms.get(arm).cloned().unwrap_or(Value::Null),
                            "settings_sha256": "c".repeat(64),
                            "passed": index < complete || variant == "old",
                        }));
                    }
                }
            }
            let mut matched_plan = json!({
                "tasks_sha256": "8".repeat(64),
                "grader_sha256": grader_digest.clone(),
                "settings_sha256": "c".repeat(64),
                "gate_sha256": "0".repeat(64),
                "arms": arms,
                "scenarios": scenarios,
            });
            let matched_results = json!({
                "tasks_sha256": "8".repeat(64),
                "grader_sha256": grader_digest.clone(),
                "rows": rows,
            });
            let mut gate = gate_report();
            if let Some(object) = gate.as_object_mut() {
                object.insert("evolved_sha256".to_owned(), json!(digest(&learned)));
            }
            let gate_path = here.join("gate.json");
            fs::write(&gate_path, serde_json::to_string(&gate)?)?;
            if let Some(object) = matched_plan.as_object_mut() {
                object.insert("gate_sha256".to_owned(), json!(pin(&gate_path)?));
            }
            let matched_plan_path = here.join("matched-plan.json");
            fs::write(&matched_plan_path, serde_json::to_string(&matched_plan)?)?;
            fs::write(
                here.join("matched-results.json"),
                serde_json::to_string(&matched_results)?,
            )?;
            fs::write(here.join("texts.json"), serde_json::to_string(&texts)?)?;
            let matched_plan_sha256 = pin(&matched_plan_path)?;
            let outcome = run_with_transport(
                &[
                    "matched-baselines".to_owned(),
                    here.join("matched-results.json").display().to_string(),
                    "--plan".to_owned(),
                    matched_plan_path.display().to_string(),
                    "--plan-sha256".to_owned(),
                    matched_plan_sha256,
                    "--gate".to_owned(),
                    gate_path.display().to_string(),
                ],
                &FsTransport,
            );
            assert_eq!(
                outcome.exit_code, 0,
                "the matched panel must clear: {}",
                outcome.stderr
            );
            let matched_path = here.join("matched.json");
            fs::write(&matched_path, &outcome.stdout)?;
            let matched_sha256 = pin(&matched_path)?;
            for (stage, indices) in [("select", &SELECT), ("confirm", &CONFIRM)] {
                let mut arms = Map::new();
                for arm in ARMS {
                    let artifact = rival_ids.get(arm).cloned().flatten();
                    arms.insert(arm.to_owned(), artifact.map_or(Value::Null, Value::String));
                }
                let mut families = Map::new();
                for index in indices {
                    let mut member = Map::new();
                    member.insert(format!("t{index}"), json!(["new"]));
                    families.insert(format!("f{index}"), Value::Object(member));
                }
                let mut plan = Map::new();
                plan.insert("tasks_sha256".to_owned(), json!(digest(stage)));
                plan.insert("grader_sha256".to_owned(), json!(grader_digest.clone()));
                plan.insert("settings_sha256".to_owned(), json!("c".repeat(64)));
                plan.insert("matched_sha256".to_owned(), json!(matched_sha256.clone()));
                plan.insert("base_sha256".to_owned(), json!("e".repeat(64)));
                plan.insert("arms".to_owned(), Value::Object(arms));
                plan.insert("terms".to_owned(), json!(["CONTRIBUTING.md", "changelog"]));
                plan.insert("learned_from".to_owned(), json!(["seen"]));
                plan.insert("families".to_owned(), Value::Object(families));
                plan.insert("repeats".to_owned(), json!(1));
                plan.insert("max_requests".to_owned(), json!(20));
                plan.insert("max_attempts".to_owned(), json!(2));
                plan.insert("min_gain_points".to_owned(), json!(10));
                plan.insert("attempt_ledger".to_owned(), json!(true));
                fs::write(
                    here.join(format!("{stage}.json")),
                    serde_json::to_string(&Value::Object(plan))?,
                )?;
            }
        }
        let mut camp = Graded {
            dir,
            root,
            order,
            ids,
            origins: None,
            pin: String::new(),
            grader,
            run,
            reports: BTreeMap::new(),
            controls: None,
        };
        camp.seal()?;
        let mut reports = BTreeMap::new();
        for stage in ["select", "confirm"] {
            let plan_text =
                fs::read_to_string(camp.root.join("alpha").join(format!("{stage}.json")))?;
            let plan: Value = serde_json::from_str(&plan_text)?;
            let (_, report) = check_with(
                camp.dir.path(),
                &camp.grader,
                &cell(),
                None,
                Some(plan),
                None,
                None,
                helpers,
            )?;
            reports.insert(stage, report.map_err(failure)?);
        }
        camp.reports = reports;
        Ok(camp)
    }

    /// Rewrite `campaign.json` from the plans on disk and pin it again.
    fn seal(&mut self) -> TestResult<()> {
        let path = self.root.join("campaign.json");
        let mut rivals = Vec::new();
        for name in &self.order {
            let mut entry = Map::new();
            entry.insert("name".to_owned(), json!(name.as_str()));
            for stage in ["select", "confirm"] {
                let digest = pin(&self.root.join(name).join(format!("{stage}.json")))?;
                entry.insert(format!("{stage}_sha256"), json!(digest));
            }
            rivals.push(Value::Object(entry));
        }
        let mut campaign = Map::new();
        campaign.insert("rivals".to_owned(), Value::Array(rivals));
        if let Some(origins) = &self.origins {
            campaign.insert("origins".to_owned(), origins.clone());
        }
        if let Some(controls) = &self.controls {
            campaign.insert(
                "grader_controls".to_owned(),
                Value::Object(
                    controls
                        .iter()
                        .map(|(stage, digest)| (stage.clone(), json!(digest.clone())))
                        .collect(),
                ),
            );
        }
        fs::write(&path, serde_json::to_string(&Value::Object(campaign))?)?;
        self.pin = pin(&path)?;
        Ok(())
    }

    /// Run one rival-confirmation subcommand and capture its outcome.
    fn do_cmd(&self, cmd: &str) -> (i32, Result<Value, String>) {
        run_rival_cmd(&self.root, &self.pin, cmd)
    }

    /// Run one attempt-ledger subcommand on one rival's stage ledger.
    fn ledger(&self, cmd: &str, name: &str, stage: &str, rest: &[String]) -> LedgerOutcome {
        let here = self.root.join(name);
        let mut args = vec![
            cmd.to_owned(),
            here.join(format!("{stage}.jsonl")).display().to_string(),
            "--plan".to_owned(),
            here.join(format!("{stage}.json")).display().to_string(),
        ];
        args.extend(rest.iter().cloned());
        ledger_run(&args)
    }

    /// Write one control report per stage, pin them, and reseal the campaign.
    fn use_reports(&mut self, select: Value, confirm: Value) -> TestResult<()> {
        let mut given = BTreeMap::new();
        for (stage, report) in [("select", select), ("confirm", confirm)] {
            let path = self.root.join(format!("{stage}-controls.json"));
            fs::write(&path, serde_json::to_string(&report)?)?;
            given.insert(stage.to_owned(), pin(&path)?);
        }
        self.controls = Some(given);
        self.seal()
    }

    /// Fill one stage's ledger: the learned arm answers `answer` for its
    /// first `wins` tasks, every other arm answers prose and fails.
    fn fill(&self, name: &str, stage: &str, wins: u64, answer: &str) -> TestResult<()> {
        let indices: &[u64] = if stage == "select" { &SELECT } else { &CONFIRM };
        for arm in ARMS {
            for (position, index) in indices.iter().enumerate() {
                let won = arm == "learned" && u64::try_from(position)? < wins;
                let artifact = self
                    .ids
                    .get(name)
                    .and_then(|ids| ids.get(arm))
                    .cloned()
                    .flatten();
                let reply = if won { answer } else { "nothing" };
                let rest = vec![
                    "--arm".to_owned(),
                    arm.to_owned(),
                    "--task".to_owned(),
                    format!("t{index}"),
                    "--variant".to_owned(),
                    "new".to_owned(),
                    "--repeat".to_owned(),
                    "0".to_owned(),
                    "--".to_owned(),
                    "sh".to_owned(),
                    self.run.display().to_string(),
                    self.grader.display().to_string(),
                    arm.to_owned(),
                    artifact.as_deref().unwrap_or("").to_owned(),
                    reply.to_owned(),
                ];
                assert_eq!(
                    self.ledger("run", name, stage, &rest).exit_code,
                    0,
                    "{arm} t{index} did not finish"
                );
            }
        }
        Ok(())
    }

    /// Screen both rivals on the learned answer, select the leader, then
    /// confirm it answering `answer`.
    fn play(&self, answer: &str) -> TestResult<(i32, Result<Value, String>)> {
        for (name, wins) in [("alpha", 3_u64), ("beta", 6)] {
            assert_eq!(self.ledger("new", name, "select", &[]).exit_code, 0);
            self.fill(name, "select", wins, answer)?;
        }
        let (code, result) = self.do_cmd("select");
        assert_eq!(code, 0, "{result:?}");
        self.fill("beta", "confirm", 6, answer)?;
        Ok(self.do_cmd("confirm"))
    }
}

#[test]
fn blind_grader_confirms_wrong_answers_unless_checked_first() -> TestResult {
    // One scripted agent: the learned arm answers WRONG, every other arm
    // answers prose. The real grader scores it.
    let cases: [(&str, &str); 2] = [
        ("any_order", "name,size\nc,1\nb,2\na,3\n"),
        ("first_rows", "name,size\na,3\nb,2\n"),
    ];
    for (mode, wrong) in cases {
        let mut camp = Graded::new(mode)?;
        let select = camp
            .reports
            .get("select")
            .cloned()
            .ok_or_else(|| failure("missing select report"))?;
        let confirm = camp
            .reports
            .get("confirm")
            .cloned()
            .ok_or_else(|| failure("missing confirm report"))?;
        camp.use_reports(select, confirm)?;
        let (code, result) = camp.do_cmd("check");
        assert_eq!(code, 2, "{mode}");
        assert!(refused(result)?.contains("grader controls hold"), "{mode}");
        // The same campaign without the opt-in check confirms wrong answers.
        camp.controls = None;
        camp.seal()?;
        assert_eq!(camp.do_cmd("check").0, 0, "{mode}");
        let (code, got) = camp.play(wrong)?;
        let got = got.map_err(failure)?;
        assert_eq!(
            (
                code,
                got["decision"].clone(),
                got["against"]["absent"]["gain_points"].clone()
            ),
            (0, json!("content_supported"), json!(100.0)),
            "{mode}"
        );
    }
    Ok(())
}

#[test]
fn watchful_grader_changes_nothing_else() -> TestResult {
    let mut camp = Graded::new("strict")?;
    let plain = camp.do_cmd("check");
    let select = camp
        .reports
        .get("select")
        .cloned()
        .ok_or_else(|| failure("missing select report"))?;
    let confirm = camp
        .reports
        .get("confirm")
        .cloned()
        .ok_or_else(|| failure("missing confirm report"))?;
    camp.use_reports(select, confirm)?;
    assert_eq!(camp.do_cmd("check"), plain);
    let (code, got) = camp.play(GOOD)?;
    let got = got.map_err(failure)?;
    assert_eq!(
        (code, got["decision"].clone()),
        (0, json!("content_supported"))
    );
    Ok(())
}

#[test]
fn incomplete_or_foreign_control_reports_are_refused() -> TestResult {
    let mut camp = Graded::new("strict")?;
    let select = camp
        .reports
        .get("select")
        .cloned()
        .ok_or_else(|| failure("missing select report"))?;
    let confirm = camp
        .reports
        .get("confirm")
        .cloned()
        .ok_or_else(|| failure("missing confirm report"))?;

    // The confirm stage pinned the select stage's report.
    camp.use_reports(select.clone(), select.clone())?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("another task set"));

    // The select report stopped covering the planned tasks and variants.
    let mut uncovered = select.clone();
    if let Some(object) = uncovered.as_object_mut() {
        object.insert("covered".to_owned(), json!({}));
    }
    camp.use_reports(uncovered, confirm.clone())?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("do not cover"));

    // The select report is about another grader.
    let mut other = select.clone();
    if let Some(object) = other.as_object_mut() {
        object.insert("grader_sha256".to_owned(), json!("b".repeat(64)));
    }
    camp.use_reports(other, confirm.clone())?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("another task set or grader"));

    // The select report is not a grader control report at all.
    let mut scoped = select.clone();
    if let Some(object) = scoped.as_object_mut() {
        object.insert("scope".to_owned(), json!("x"));
    }
    camp.use_reports(scoped, confirm.clone())?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("not a grader control report"));

    for (field, value) in [
        ("grader_runs", json!(0)),
        ("missed", json!(["injected"])),
        ("rejected", json!(["injected"])),
        ("controls_sha256", json!(null)),
        ("unexpected", json!(true)),
    ] {
        let mut malformed = select.clone();
        if let Some(object) = malformed.as_object_mut() {
            object.insert(field.to_owned(), value);
        }
        camp.use_reports(malformed, confirm.clone())?;
        let (code, result) = camp.do_cmd("check");
        assert_eq!(code, 2, "{field}");
        assert!(refused(result)?.contains("grader control"), "{field}");
    }

    // Good reports again, but the file no longer holds the pinned bytes.
    camp.use_reports(select.clone(), confirm)?;
    fs::write(camp.root.join("select-controls.json"), "{}")?;
    assert!(refused(camp.do_cmd("check").1)?.contains("digest mismatch"));

    // The campaign pins a report for each stage.
    let Some(mut controls) = camp.controls.clone() else {
        return Err(failure("missing pinned controls"));
    };
    controls.remove("select");
    camp.controls = Some(controls);
    camp.seal()?;
    assert!(refused(camp.do_cmd("check").1)?.contains("each stage"));
    Ok(())
}

#[test]
fn changed_grader_file_stops_the_campaign() -> TestResult {
    let cases: [(&str, Option<&str>); 4] = [
        ("rows.sh", Some(BLIND)),
        ("key.txt", Some(SWAPPED)),
        ("grade.sh", Some("#!/bin/sh\necho false\n")),
        ("rows.sh", None),
    ];
    for (name, replacement) in cases {
        let camp = Graded::helped(&["rows.sh", "key.txt"])?;
        assert_eq!(camp.do_cmd("check").0, 0, "{name}");
        let path = camp.dir.path().join(name);
        let old = fs::read(&path)?;
        match replacement {
            Some(text) => fs::write(&path, text)?,
            None => fs::remove_file(&path)?,
        }
        let (code, result) = camp.do_cmd("check");
        assert_eq!(code, 2, "{name}");
        let error = refused(result)?;
        assert!(error.contains(name), "{name}: {error}");
        fs::write(&path, old)?;
        assert_eq!(camp.do_cmd("check").0, 0, "{name}");
    }
    Ok(())
}

#[test]
fn helper_edited_before_confirmation_cannot_confirm_wrong_answers() -> TestResult {
    let cases: [(&[&str], i32, &str); 2] = [
        (&[], 0, "content_supported"),
        (&["rows.sh", "key.txt"], 2, "rows.sh"),
    ];
    for (helpers, want_code, want_text) in cases {
        let camp = Graded::helped(helpers)?;
        for (name, wins) in [("alpha", 3_u64), ("beta", 6)] {
            assert_eq!(camp.ledger("new", name, "select", &[]).exit_code, 0);
            camp.fill(name, "select", wins, GOOD)?;
        }
        assert_eq!(camp.do_cmd("select").0, 0);
        fs::write(camp.dir.path().join("rows.sh"), BLIND)?;
        camp.fill("beta", "confirm", 6, SWAPPED)?;
        let (code, result) = camp.do_cmd("confirm");
        assert_eq!(code, want_code, "{helpers:?}");
        if want_code == 0 {
            let got = result.map_err(failure)?;
            assert_eq!(got["decision"], json!(want_text), "{helpers:?}");
        } else {
            assert!(refused(result)?.contains(want_text), "{helpers:?}");
        }
    }
    Ok(())
}

#[test]
fn helpers_are_recorded_only_when_named() -> TestResult {
    let plain = Graded::helped(&[])?;
    assert!(
        plain
            .reports
            .values()
            .all(|report| report.get("files").is_none())
    );
    drop(plain);

    let camp = Graded::helped(&["rows.sh"])?;
    let grade_path = camp.dir.path().join("grade.sh");
    let rows_path = camp.dir.path().join("rows.sh");
    let mut expected = Map::new();
    expected.insert(
        grade_path.display().to_string(),
        json!(sha256(&fs::read(&grade_path)?)),
    );
    expected.insert(
        rows_path.display().to_string(),
        json!(sha256(&fs::read(&rows_path)?)),
    );
    let expected = Value::Object(expected);
    for report in camp.reports.values() {
        assert_eq!(report["files"], expected);
    }
    Ok(())
}

#[test]
fn helper_edited_while_the_controls_run_is_refused() -> TestResult {
    let dir = TempDir::new()?;
    let grader = write_grader(dir.path(), "strict")?;
    let script = fs::read_to_string(&grader)?.replacen(
        "#!/bin/sh\n",
        "#!/bin/sh\nprintf '#' >> \"$(dirname \"$0\")/log.txt\"\n",
        1,
    );
    fs::write(&grader, script)?;
    let helper = dir.path().join("log.txt");
    fs::write(&helper, "")?;
    let (code, result) = check_with(
        dir.path(),
        &grader,
        &cell(),
        None,
        None,
        None,
        None,
        &[helper],
    )?;
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("while the controls ran"));
    Ok(())
}

#[test]
fn symlinked_declared_helper_is_refused() -> TestResult {
    let dir = TempDir::new()?;
    let grader = write_helped_grader(dir.path())?;
    let target = dir.path().join("outside.txt");
    fs::write(&target, "outside")?;
    let leaf = dir.path().join("linked.txt");
    std::os::unix::fs::symlink(&target, &leaf)?;
    let (code, result) = check_with(
        dir.path(),
        &grader,
        &cell(),
        None,
        None,
        None,
        None,
        &[leaf],
    )?;
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("symbolic link"));

    let outside = TempDir::new()?;
    let target = outside.path().join("helper.txt");
    fs::write(&target, "helper")?;
    let ancestor = dir.path().join("linked-dir");
    std::os::unix::fs::symlink(outside.path(), &ancestor)?;
    let nested = ancestor.join("helper.txt");
    let (code, result) = check_with(
        dir.path(),
        &grader,
        &cell(),
        None,
        None,
        None,
        None,
        &[nested],
    )?;
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("symbolic link"));
    Ok(())
}
