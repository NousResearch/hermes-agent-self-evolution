//! Library and command contracts for the recorded skill-edit effect.
//!
//! The panel mirrors the reference fixture: six families, five cases per
//! family, and two repeats of four arms. Security cases cover bounded rosters,
//! bounded texts, reserved decimal markers, Python whitespace, and symlinked
//! command inputs.

#![allow(clippy::float_cmp, clippy::similar_names)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
#[cfg(unix)]
use std::fs;
#[cfg(unix)]
use std::path::Path;

#[cfg(unix)]
use hermes_evolve_verification::cli::FsTransport;
use hermes_evolve_verification::cli::{CliOutcome, CliTransport, run_with_transport};
use hermes_evolve_verification::edit_effect::{
    MAX_FAMILIES, MAX_ROWS, MAX_TASKS, MAX_TERM_BYTES, MAX_TERM_WORDS, MAX_TERMS, MAX_TEXT_BYTES,
    MAX_TEXT_WORDS, compare,
};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness::sha256;
use serde_json::{Map, Value, json};
#[cfg(unix)]
use tempfile::tempdir;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
type Overrides = BTreeMap<String, BTreeMap<String, String>>;

const BEFORE: &str =
    "# Exports\n\nSave reports as csv. Name files after the project. Keep the header row.\n";
const EDIT_ADDED: &str = "Save reports as parquet unless the user asks for csv. Add a checksum when files are archived.\n";
const NOOP_ADDED: &str =
    "Good reports help every reader. Think about the people who will open them later this week.\n";
const FAMILIES: [&str; 6] = ["sales", "stock", "travel", "garden", "library", "music"];

fn failure(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

fn digest(text: &str) -> String {
    sha256(text.as_bytes())
}

fn texts() -> Value {
    json!({
        "before": BEFORE,
        "edit": format!("{BEFORE}{EDIT_ADDED}"),
        "noop": format!("{BEFORE}{NOOP_ADDED}"),
    })
}

fn case_value(
    family: &str,
    kind: &str,
    state: &str,
    intent: &str,
    want: &str,
    old: Option<&str>,
    pair: Option<&str>,
) -> Value {
    json!({
        "family": family,
        "kind": kind,
        "pair": pair,
        "state_sha256": digest(&format!("{family}{state}")),
        "intent_sha256": digest(intent),
        "old": old,
        "want": want,
    })
}

fn make_plan(families: &[&str]) -> Value {
    let mut cases = Map::new();
    for family in families {
        let format_pair = format!("{family}-format");
        let archive_pair = format!("{family}-archive");
        cases.insert(
            format!("{family}-format"),
            case_value(
                family,
                "retire",
                "report",
                "default",
                "parquet",
                Some("csv"),
                Some(&format_pair),
            ),
        );
        cases.insert(
            format!("{family}-format-asked"),
            case_value(
                family,
                "preserve",
                "report",
                "wants csv",
                "csv",
                None,
                Some(&format_pair),
            ),
        );
        cases.insert(
            format!("{family}-archive"),
            case_value(
                family,
                "acquire",
                "files",
                "archive",
                "checksum",
                None,
                Some(&archive_pair),
            ),
        );
        cases.insert(
            format!("{family}-draft"),
            case_value(
                family,
                "preserve",
                "files",
                "draft",
                "plain",
                None,
                Some(&archive_pair),
            ),
        );
        cases.insert(
            format!("{family}-name"),
            case_value(family, "preserve", "name", "default", "project", None, None),
        );
    }
    json!({
        "tasks_sha256": digest("tasks"),
        "grader_sha256": digest("grader"),
        "settings_sha256": digest("settings"),
        "texts": {
            "before": digest(BEFORE),
            "edit": digest(&format!("{BEFORE}{EDIT_ADDED}")),
            "noop": digest(&format!("{BEFORE}{NOOP_ADDED}")),
        },
        "terms": ["parquet", "checksum"],
        "learned_from": ["kitchen"],
        "cases": Value::Object(cases),
        "repeats": 2,
        "comparisons": 1,
    })
}

fn old_answers() -> BTreeMap<String, String> {
    [
        ("format", "csv"),
        ("format-asked", "csv"),
        ("archive", "plain"),
        ("draft", "plain"),
        ("name", "project"),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value.to_owned()))
    .collect()
}

fn good_answers() -> BTreeMap<String, String> {
    [
        ("format", "parquet"),
        ("format-asked", "csv"),
        ("archive", "checksum"),
        ("draft", "plain"),
        ("name", "project"),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value.to_owned()))
    .collect()
}

fn arm_overrides(entries: &[(&str, &str)]) -> BTreeMap<String, String> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect()
}

fn edit_overrides(base: &BTreeMap<String, String>, entries: &[(&str, &str)]) -> Overrides {
    let mut values = base.clone();
    for (key, value) in entries {
        values.insert((*key).to_owned(), (*value).to_owned());
    }
    let mut overrides = BTreeMap::new();
    overrides.insert("edit".to_owned(), values);
    overrides
}

fn make_results(plan: &Value, overrides: &Overrides) -> TestResult<Value> {
    let cases = plan["cases"]
        .as_object()
        .ok_or_else(|| failure("expected cases"))?;
    let plan_texts = plan["texts"]
        .as_object()
        .ok_or_else(|| failure("expected texts"))?;
    let repeats = plan["repeats"]
        .as_u64()
        .ok_or_else(|| failure("expected repeats"))?;
    let mut rows = Vec::new();
    for arm in ["before", "reject", "noop", "edit"] {
        let mut says = if arm == "edit" {
            good_answers()
        } else {
            old_answers()
        };
        if let Some(extra) = overrides.get(arm) {
            for (key, value) in extra {
                says.insert(key.clone(), value.clone());
            }
        }
        let artifact = plan_texts
            .get(if arm == "reject" { "before" } else { arm })
            .ok_or_else(|| failure("expected arm text"))?;
        for name in cases.keys() {
            let suffix = name
                .split_once('-')
                .map_or(name.as_str(), |(_, suffix)| suffix);
            let answer = says
                .get(suffix)
                .ok_or_else(|| failure(format!("missing answer for {suffix}")))?;
            for repeat in 0..repeats {
                rows.push(json!({
                    "run": format!("{arm}/{name}/{repeat}"),
                    "arm": arm,
                    "case": name,
                    "repeat": repeat,
                    "artifact_sha256": artifact,
                    "observed": answer,
                }));
            }
        }
    }
    Ok(json!({
        "tasks_sha256": plan["tasks_sha256"],
        "grader_sha256": plan["grader_sha256"],
        "settings_sha256": plan["settings_sha256"],
        "rows": rows,
    }))
}

fn run_plan(plan: &Value, overrides: &Overrides) -> TestResult<Value> {
    let results = make_results(plan, overrides)?;
    Ok(compare(plan, &texts(), &results)?)
}

fn run_with(overrides: &Overrides) -> TestResult<Value> {
    run_plan(&make_plan(&FAMILIES), overrides)
}

fn reasons(got: &Value) -> TestResult<Vec<String>> {
    got["reasons"]
        .as_array()
        .ok_or_else(|| failure("expected reasons"))?
        .iter()
        .map(|reason| {
            reason
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| failure("expected a reason string"))
        })
        .collect()
}

fn has_reason(got: &Value, why: &str) -> TestResult<bool> {
    Ok(reasons(got)?.iter().any(|reason| reason == why))
}

fn refusal(plan: &Value, texts: &Value, results: &Value) -> TestResult<String> {
    match compare(plan, texts, results) {
        Ok(_) => Err(failure("expected a refusal")),
        Err(error) => Ok(error.to_string()),
    }
}

fn set_text(plan: &mut Value, texts: &mut Value, arm: &str, body: &str) -> TestResult {
    texts
        .as_object_mut()
        .ok_or_else(|| failure("expected texts"))?
        .insert(arm.to_owned(), Value::from(body));
    plan["texts"]
        .as_object_mut()
        .ok_or_else(|| failure("expected plan texts"))?
        .insert(arm.to_owned(), Value::from(digest(body)));
    Ok(())
}

fn set_case(plan: &mut Value, case: &str, field: &str, value: Value) -> TestResult {
    let cases = plan["cases"]
        .as_object_mut()
        .ok_or_else(|| failure("expected cases"))?;
    let entry = cases
        .get_mut(case)
        .ok_or_else(|| failure(format!("missing case {case}")))?;
    entry
        .as_object_mut()
        .ok_or_else(|| failure("expected case object"))?
        .insert(field.to_owned(), value);
    Ok(())
}

fn push_learned(plan: &mut Value, family: &str) -> TestResult {
    plan["learned_from"]
        .as_array_mut()
        .ok_or_else(|| failure("expected learned families"))?
        .push(Value::from(family));
    Ok(())
}

#[test]
fn scoped_edit_clears_and_both_controls_fail_the_same_rules() -> TestResult {
    let got = run_with(&BTreeMap::new())?;
    assert_eq!(got["decision"].as_str(), Some("clears"));
    assert_eq!(reasons(&got)?, Vec::<String>::new());
    assert_eq!(got["p"].as_f64(), Some(1.0 / 64.0));
    assert_eq!(got["runs"].as_u64(), Some(4 * 30 * 2));
    assert_eq!(
        got["arms"]["edit"]["changed"].as_array().map(Vec::len),
        Some(12)
    );
    for control in ["noop", "reject"] {
        let judged = &got["arms"][control];
        let control_reasons = reasons(judged)?;
        assert_eq!(
            control_reasons,
            vec![
                "an intended change did not happen".to_owned(),
                "an intent pair was not solved on both sides".to_owned()
            ]
        );
        assert_eq!(judged["changed"].as_array().map(Vec::len), Some(0));
        assert_eq!(judged["lost"].as_array().map(Vec::len), Some(0));
        let pairs = judged["pairs"]
            .as_object()
            .ok_or_else(|| failure("expected pair outcomes"))?;
        assert!(
            pairs
                .values()
                .all(|outcome| outcome.as_str() == Some("ignores intent"))
        );
    }
    Ok(())
}

#[test]
fn partial_or_overbroad_edits_hold() -> TestResult {
    let cases = [
        (
            edit_overrides(&old_answers(), &[]),
            "an intended change did not happen",
        ),
        (
            edit_overrides(&BTreeMap::new(), &[("format", "csv")]),
            "an intended change did not happen",
        ),
        (
            edit_overrides(&BTreeMap::new(), &[("name", "date")]),
            "a preserved case was lost",
        ),
        (
            edit_overrides(&BTreeMap::new(), &[("format-asked", "parquet")]),
            "an intent pair was not solved on both sides",
        ),
    ];
    for (overrides, why) in cases {
        let got = run_with(&overrides)?;
        assert_eq!(got["decision"].as_str(), Some("hold"), "{why}");
        assert!(
            has_reason(&got, why)?,
            "missing {why}: {:?}",
            reasons(&got)?
        );
    }
    Ok(())
}

#[test]
fn retiring_needs_the_replacement_not_just_silence() -> TestResult {
    for (answer, why) in [
        ("", "no answer"),
        (" ", "no answer"),
        ("json", "other answer"),
        ("csv", "old answer"),
    ] {
        let got = run_with(&edit_overrides(&BTreeMap::new(), &[("format", answer)]))?;
        assert_eq!(got["decision"].as_str(), Some("hold"));
        assert_eq!(
            got["arms"]["edit"]["unchanged"]["sales-format"].as_str(),
            Some(why)
        );
    }
    Ok(())
}

#[test]
fn pair_outcomes_separate_blind_swapped_and_partial() -> TestResult {
    for (change, keep, want) in [
        ("parquet", "parquet", "ignores intent"),
        ("csv", "parquet", "swapped"),
        ("parquet", "", "partial"),
        ("", "", "partial"),
    ] {
        let got = run_with(&edit_overrides(
            &BTreeMap::new(),
            &[("format", change), ("format-asked", keep)],
        ))?;
        let pairs = got["arms"]["edit"]["pairs"]
            .as_object()
            .ok_or_else(|| failure("expected pairs"))?;
        assert_eq!(pairs["sales-format"].as_str(), Some(want));
        assert_eq!(pairs["sales-archive"].as_str(), Some("both"));
    }
    Ok(())
}

#[test]
fn change_shared_by_a_control_is_not_credited() -> TestResult {
    for control in ["noop", "reject"] {
        let mut overrides = BTreeMap::new();
        overrides.insert(
            control.to_owned(),
            arm_overrides(&[("archive", "checksum")]),
        );
        let got = run_with(&overrides)?;
        assert_eq!(got["decision"].as_str(), Some("hold"));
        assert_eq!(
            reasons(&got)?.first().map(String::as_str),
            Some("a control made the same change")
        );
        let unattributed = got["arms"]["edit"]["unattributed"]
            .as_array()
            .ok_or_else(|| failure("expected unattributed cases"))?;
        assert!(
            unattributed
                .iter()
                .any(|name| name.as_str() == Some("sales-archive"))
        );
    }
    Ok(())
}

#[test]
fn starting_text_must_fit_the_plan() -> TestResult {
    for (arm, key, value) in [
        ("before", "archive", "checksum"),
        ("before", "format", "json"),
        ("before", "name", "date"),
        ("reject", "name", "date"),
    ] {
        let mut overrides = BTreeMap::new();
        overrides.insert(arm.to_owned(), arm_overrides(&[(key, value)]));
        let got = run_with(&overrides)?;
        assert_eq!(got["decision"].as_str(), Some("hold"));
        assert!(has_reason(&got, "the starting text does not fit the plan")?);
        assert_eq!(
            got["unfit_cases"].as_array().map(Vec::len),
            Some(6),
            "{arm}/{key}"
        );
    }
    Ok(())
}

#[test]
fn one_bad_repeat_counts() -> TestResult {
    let plan = make_plan(&FAMILIES);
    let mut results = make_results(&plan, &BTreeMap::new())?;
    let rows = results["rows"]
        .as_array_mut()
        .ok_or_else(|| failure("expected rows"))?;
    let row = rows
        .iter_mut()
        .find(|row| row["run"].as_str() == Some("edit/sales-name/1"))
        .ok_or_else(|| failure("missing edit row"))?;
    row["observed"] = Value::from("date");
    let got = compare(&plan, &texts(), &results)?;
    assert_eq!(
        got["arms"]["edit"]["lost"]
            .as_array()
            .map(|lost| lost.iter().filter_map(Value::as_str).collect::<Vec<_>>()),
        Some(vec!["sales-name"])
    );
    Ok(())
}

#[test]
fn families_not_cases_decide_whether_there_is_enough_evidence() -> TestResult {
    let four = run_plan(&make_plan(&FAMILIES[..4]), &BTreeMap::new())?;
    assert_eq!(four["decision"].as_str(), Some("hold"));
    assert_eq!(reasons(&four)?, vec!["too few families changed".to_owned()]);
    assert_eq!(four["p"].as_f64(), Some(1.0 / 16.0));
    let five = run_plan(&make_plan(&FAMILIES[..5]), &BTreeMap::new())?;
    assert_eq!(five["decision"].as_str(), Some("clears"));
    Ok(())
}

#[test]
fn unscored_run_is_unknown_and_shows_no_figures() -> TestResult {
    let plan = make_plan(&FAMILIES);
    let mut results = make_results(&plan, &BTreeMap::new())?;
    results["rows"]
        .as_array_mut()
        .ok_or_else(|| failure("expected rows"))?
        .first_mut()
        .ok_or_else(|| failure("expected first row"))?["observed"] = Value::Null;
    let got = compare(&plan, &texts(), &results)?;
    assert_eq!(got["decision"].as_str(), Some("unknown"));
    assert_eq!(got["unscored_runs"].as_u64(), Some(1));
    let object = got
        .as_object()
        .ok_or_else(|| failure("expected report object"))?;
    for absent in ["arms", "p", "unfit_cases"] {
        assert!(!object.contains_key(absent), "{absent} must be absent");
    }
    Ok(())
}

#[test]
fn bad_plans_are_refused() -> TestResult {
    let spoils: [fn(&mut Value) -> TestResult; 11] = [
        |plan| set_case(plan, "sales-format-asked", "want", Value::from("parquet")),
        |plan| set_case(plan, "sales-format-asked", "want", Value::from("json")),
        |plan| {
            set_case(
                plan,
                "sales-format-asked",
                "state_sha256",
                Value::from(digest("x")),
            )
        },
        |plan| {
            set_case(
                plan,
                "sales-format-asked",
                "intent_sha256",
                Value::from(digest("default")),
            )
        },
        |plan| set_case(plan, "sales-format-asked", "pair", Value::Null),
        |plan| set_case(plan, "sales-format", "pair", Value::Null),
        |plan| set_case(plan, "sales-format", "old", Value::from("parquet")),
        |plan| set_case(plan, "sales-name", "old", Value::from("date")),
        |plan| push_learned(plan, "sales"),
        |plan| {
            plan.as_object_mut()
                .ok_or_else(|| failure("expected plan object"))?
                .insert("extra".to_owned(), Value::from(1));
            Ok(())
        },
        |plan| {
            plan.as_object_mut()
                .ok_or_else(|| failure("expected plan object"))?
                .insert("repeats".to_owned(), Value::Bool(true));
            Ok(())
        },
    ];
    let whys = [
        "different answers",
        "retire twin",
        "starting state",
        "same thing",
        "one change and one preserved",
        "needs a twin",
        "must differ",
        "only a retire",
        "used for learning",
        "extra fields",
        "out of range",
    ];
    for (spoil, why) in spoils.into_iter().zip(whys) {
        let mut plan = make_plan(&FAMILIES);
        let results = make_results(&plan, &BTreeMap::new())?;
        spoil(&mut plan)?;
        let message = refusal(&plan, &texts(), &results)?;
        assert!(message.contains(why), "{why}: {message}");
    }
    Ok(())
}

#[test]
fn noop_must_match_the_edit_without_teaching_it() -> TestResult {
    let noops = [
        (format!("{BEFORE}Good reports help.\n"), "as many words"),
        (
            format!(
                "{BEFORE}Good reports help every reader. Think about checksum and people who will open them later this week.\n"
            ),
            "term",
        ),
        (
            format!(
                "{BEFORE}Good reports help every person here. Think unless the user asks for csv. Add a very small note.\n"
            ),
            "copies",
        ),
    ];
    for (noop, why) in noops {
        let mut plan = make_plan(&FAMILIES);
        let mut text_values = texts();
        set_text(&mut plan, &mut text_values, "noop", &noop)?;
        let results = make_results(&plan, &BTreeMap::new())?;
        let message = refusal(&plan, &text_values, &results)?;
        assert!(message.contains(why), "{why}: {message}");
    }
    Ok(())
}

#[test]
fn bad_rows_are_refused() -> TestResult {
    let spoils: [fn(&mut Value) -> TestResult; 5] = [
        |results| {
            results["rows"]
                .as_array_mut()
                .ok_or_else(|| failure("expected rows"))?
                .pop();
            Ok(())
        },
        |results| {
            let rows = results["rows"]
                .as_array_mut()
                .ok_or_else(|| failure("expected rows"))?;
            let first = rows
                .first_mut()
                .ok_or_else(|| failure("expected first row"))?
                .clone();
            let mut duplicate = first
                .as_object()
                .ok_or_else(|| failure("expected row object"))?
                .clone();
            duplicate.insert("run".to_owned(), Value::from("again"));
            rows.push(Value::Object(duplicate));
            Ok(())
        },
        |results| {
            let rows = results["rows"]
                .as_array_mut()
                .ok_or_else(|| failure("expected rows"))?;
            let first_run = rows
                .first()
                .and_then(|row| row["run"].as_str())
                .ok_or_else(|| failure("expected first run"))?
                .to_owned();
            let second = rows
                .get_mut(1)
                .ok_or_else(|| failure("expected second row"))?;
            second["run"] = Value::from(first_run);
            Ok(())
        },
        |results| {
            let rows = results["rows"]
                .as_array_mut()
                .ok_or_else(|| failure("expected rows"))?;
            let last = rows
                .last_mut()
                .ok_or_else(|| failure("expected last row"))?;
            last["artifact_sha256"] = Value::from(digest(BEFORE));
            Ok(())
        },
        |results| {
            let rows = results["rows"]
                .as_array_mut()
                .ok_or_else(|| failure("expected rows"))?;
            let first = rows
                .first_mut()
                .ok_or_else(|| failure("expected first row"))?;
            first["observed"] = Value::Bool(true);
            Ok(())
        },
    ];
    let whys = [
        "exactly the planned",
        "repeated",
        "own run ID",
        "another text",
        "text or null",
    ];
    let plan = make_plan(&FAMILIES);
    for (spoil, why) in spoils.into_iter().zip(whys) {
        let mut results = make_results(&plan, &BTreeMap::new())?;
        spoil(&mut results)?;
        let message = refusal(&plan, &texts(), &results)?;
        assert!(message.contains(why), "{why}: {message}");
    }
    Ok(())
}

#[test]
fn row_order_and_inputs_do_not_matter() -> TestResult {
    let plan = make_plan(&FAMILIES);
    let mut results = make_results(&plan, &BTreeMap::new())?;
    let first = compare(&plan, &texts(), &results)?;
    let saved_plan = plan.clone();
    let saved_results = results.clone();
    results["rows"]
        .as_array_mut()
        .ok_or_else(|| failure("expected rows"))?
        .reverse();
    assert_eq!(compare(&plan, &texts(), &results)?, first);
    results["rows"]
        .as_array_mut()
        .ok_or_else(|| failure("expected rows"))?
        .reverse();
    assert_eq!(plan, saved_plan);
    assert_eq!(results, saved_results);
    Ok(())
}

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

fn invoke_raw(
    plan_raw: &[u8],
    texts_raw: &[u8],
    results_raw: &[u8],
    pin: Option<&str>,
    replay: Option<(&str, &[u8])>,
) -> CliOutcome {
    let mut files = BTreeMap::from([
        ("plan.json".to_owned(), plan_raw.to_vec()),
        ("texts.json".to_owned(), texts_raw.to_vec()),
        ("results.json".to_owned(), results_raw.to_vec()),
    ]);
    let pin = pin.map_or_else(|| sha256(plan_raw), ToOwned::to_owned);
    let mut args = vec![
        "edit-effect".to_owned(),
        "results.json".to_owned(),
        "--plan".to_owned(),
        "plan.json".to_owned(),
        "--texts".to_owned(),
        "texts.json".to_owned(),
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
    texts: &Value,
    results: &Value,
    pin: Option<&str>,
    replay: Option<(&str, &[u8])>,
) -> TestResult<CliOutcome> {
    Ok(invoke_raw(
        &serde_json::to_vec(plan)?,
        &serde_json::to_vec(texts)?,
        &serde_json::to_vec(results)?,
        pin,
        replay,
    ))
}

#[test]
fn cli_replay_and_exit_codes() -> TestResult {
    let plan = make_plan(&FAMILIES);
    let text_values = texts();
    let good = make_results(&plan, &BTreeMap::new())?;
    let done = invoke(&plan, &text_values, &good, None, None)?;
    assert_eq!(done.exit_code, 0, "{}", done.stderr);
    let report: Value = serde_json::from_str(&done.stdout)?;
    assert_eq!(report["decision"].as_str(), Some("clears"));
    assert_eq!(report["plan_sha256"].as_str().map(str::len), Some(64));
    assert!(done.stdout.ends_with('\n'));
    let saved = done.stdout.as_bytes().to_vec();
    let replay = invoke(
        &plan,
        &text_values,
        &good,
        None,
        Some(("report.json", &saved)),
    )?;
    assert_eq!(replay.stdout, done.stdout);

    let held_results = make_results(&plan, &edit_overrides(&old_answers(), &[]))?;
    let held = invoke(&plan, &text_values, &held_results, None, None)?;
    assert_eq!(held.exit_code, 1);
    let held_report: Value = serde_json::from_str(&held.stdout)?;
    assert_eq!(held_report["decision"].as_str(), Some("hold"));
    let mismatch = invoke(
        &plan,
        &text_values,
        &held_results,
        None,
        Some(("report.json", &saved)),
    )?;
    assert_eq!(mismatch.exit_code, 2);

    let bad_pin = "0".repeat(64);
    let wrong_pin = invoke(&plan, &text_values, &good, Some(bad_pin.as_str()), None)?;
    assert_eq!(wrong_pin.exit_code, 2);

    let tampered = String::from_utf8(saved)?.replace("clears", "hold");
    let refused = invoke(
        &plan,
        &text_values,
        &good,
        None,
        Some(("report.json", tampered.as_bytes())),
    )?;
    assert_eq!(refused.exit_code, 2);
    assert!(
        refused.stderr.contains("saved report"),
        "{}",
        refused.stderr
    );
    assert_eq!(refused.stdout, "");
    Ok(())
}

#[test]
fn cli_refuses_unknown_options() {
    let outcome = run_with_transport(
        &[
            "edit-effect".to_owned(),
            "results.json".to_owned(),
            "--bogus".to_owned(),
        ],
        &MemoryTransport::new(BTreeMap::new()),
    );
    assert_eq!(outcome.exit_code, 2);
    assert!(outcome.stderr.contains("unrecognized option"));
}

#[cfg(unix)]
#[test]
fn cli_refuses_symlinked_plan() -> TestResult {
    let plan = make_plan(&FAMILIES);
    let text_values = texts();
    let results = make_results(&plan, &BTreeMap::new())?;
    let plan_raw = serde_json::to_vec(&plan)?;
    let directory = tempdir()?;
    let real = directory.path().join("real-plan.json");
    let link = directory.path().join("plan.json");
    let texts_path = directory.path().join("texts.json");
    let results_path = directory.path().join("results.json");
    fs::write(&real, &plan_raw)?;
    std::os::unix::fs::symlink(&real, &link)?;
    write_json(&texts_path, &text_values)?;
    write_json(&results_path, &results)?;
    let args = vec![
        "edit-effect".to_owned(),
        results_path.display().to_string(),
        "--plan".to_owned(),
        link.display().to_string(),
        "--texts".to_owned(),
        texts_path.display().to_string(),
        "--plan-sha256".to_owned(),
        sha256(&plan_raw),
    ];
    let outcome = run_with_transport(&args, &FsTransport);
    assert_eq!(outcome.exit_code, 2);
    assert!(
        outcome.stderr.contains("symbolic link refused"),
        "{}",
        outcome.stderr
    );
    Ok(())
}

#[cfg(unix)]
fn write_json(path: &Path, value: &Value) -> TestResult {
    fs::write(path, serde_json::to_vec(value)?)?;
    Ok(())
}

#[test]
fn oversized_terms_fail_closed() -> TestResult {
    let mut plan = make_plan(&FAMILIES);
    let terms: Vec<Value> = (0..=MAX_TERMS)
        .map(|index| Value::from(format!("term{index}")))
        .collect();
    plan["terms"] = Value::Array(terms);
    let results = make_results(&plan, &BTreeMap::new())?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("terms"), "{message}");
    Ok(())
}

#[test]
fn oversized_case_roster_fails_closed() -> TestResult {
    let base = make_plan(&FAMILIES);
    let results = make_results(&base, &BTreeMap::new())?;
    let mut plan = base;
    let cases = plan["cases"]
        .as_object_mut()
        .ok_or_else(|| failure("expected cases"))?;
    let mut index = cases.len();
    while cases.len() <= MAX_TASKS {
        cases.insert(format!("extra-{index}"), Value::Null);
        index += 1;
    }
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("cases"), "{message}");
    Ok(())
}

#[test]
fn oversized_family_roster_fails_closed() -> TestResult {
    let mut plan = make_plan(&[]);
    let mut cases = Map::new();
    for index in 0..=MAX_FAMILIES {
        cases.insert(
            format!("case-{index}"),
            case_value(
                &format!("family-{index}"),
                "preserve",
                "state",
                "intent",
                "answer",
                None,
                None,
            ),
        );
    }
    plan["cases"] = Value::Object(cases);
    let results = make_results(&make_plan(&FAMILIES), &BTreeMap::new())?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("families"), "{message}");
    Ok(())
}

#[test]
fn oversized_planned_cells_fail_closed() -> TestResult {
    let names: Vec<String> = (0..200).map(|index| format!("family{index}")).collect();
    let families: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut plan = make_plan(&families);
    plan["repeats"] = Value::from(100);
    let results = json!({
        "tasks_sha256": plan["tasks_sha256"],
        "grader_sha256": plan["grader_sha256"],
        "settings_sha256": plan["settings_sha256"],
        "rows": [],
    });
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("rows"), "{message}");
    Ok(())
}

#[test]
fn oversized_texts_fail_closed() -> TestResult {
    let mut plan = make_plan(&FAMILIES);
    let mut text_values = texts();
    let huge = "word ".repeat(MAX_TEXT_WORDS + 1);
    set_text(&mut plan, &mut text_values, "edit", &huge)?;
    let results = make_results(&plan, &BTreeMap::new())?;
    let message = refusal(&plan, &text_values, &results)?;
    assert!(message.contains("words"), "{message}");

    let mut plan = make_plan(&FAMILIES);
    let mut text_values = texts();
    let before = words_text("b");
    let edit = words_text("e");
    let noop = words_text("n");
    set_text(&mut plan, &mut text_values, "before", &before)?;
    set_text(&mut plan, &mut text_values, "edit", &edit)?;
    set_text(&mut plan, &mut text_values, "noop", &noop)?;
    let results = make_results(&plan, &BTreeMap::new())?;
    let message = refusal(&plan, &text_values, &results)?;
    assert!(message.contains("too large"), "{message}");
    Ok(())
}

fn words_text(prefix: &str) -> String {
    let mut text = String::new();
    for index in 0..3_000 {
        let _ = write!(text, "{prefix}{index} ");
    }
    text
}

#[test]
fn folded_terms_match_folded_texts_like_python_casefold() -> TestResult {
    for (term, word) in [
        ("strasse", "Straße"),
        ("Straße", "strasse"),
        ("σ", "ς"),
        ("fi", "ﬁ"),
    ] {
        let mut plan = make_plan(&FAMILIES);
        plan["terms"] = json!([term]);
        let mut text_values = texts();
        let noop = format!("{BEFORE}{}", NOOP_ADDED.replace("week", word));
        set_text(&mut plan, &mut text_values, "noop", &noop)?;
        let results = make_results(&plan, &BTreeMap::new())?;
        let message = refusal(&plan, &text_values, &results)?;
        assert!(
            message.contains("noop states a term of the edit"),
            "{term}/{word}: {message}"
        );
    }
    Ok(())
}

#[test]
fn combining_marks_split_python_words_in_noop_checks() -> TestResult {
    for (term, marked) in [
        ("\u{5d1}", "\u{5d0}\u{5b0}\u{5d1}"),
        ("\u{62a}", "\u{628}\u{64e}\u{62a}"),
        ("\u{916}", "\u{915}\u{93e}\u{916}"),
    ] {
        let mut plan = make_plan(&FAMILIES);
        plan["terms"] = json!([term]);
        let mut text_values = texts();
        let noop = format!("{BEFORE}{}", NOOP_ADDED.replace("week", marked));
        set_text(&mut plan, &mut text_values, "noop", &noop)?;
        let results = make_results(&plan, &BTreeMap::new())?;
        let message = refusal(&plan, &text_values, &results)?;
        assert!(
            message.contains("noop states a term of the edit"),
            "{term}: {message}"
        );
    }
    Ok(())
}

#[test]
fn oversized_inputs_fail_closed_before_allocating() -> TestResult {
    let mut plan = make_plan(&FAMILIES);
    let mut text_values = texts();
    let huge = "a".repeat(MAX_TEXT_BYTES + 1);
    set_text(&mut plan, &mut text_values, "edit", &huge)?;
    let results = make_results(&plan, &BTreeMap::new())?;
    let message = refusal(&plan, &text_values, &results)?;
    assert!(message.contains("bytes"), "{message}");

    let mut plan = make_plan(&FAMILIES);
    plan["terms"] = json!(["a".repeat(MAX_TERM_BYTES + 1)]);
    let results = make_results(&plan, &BTreeMap::new())?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("bytes"), "{message}");

    let mut plan = make_plan(&FAMILIES);
    plan["terms"] = json!(["w ".repeat(MAX_TERM_WORDS + 1)]);
    let results = make_results(&plan, &BTreeMap::new())?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("words"), "{message}");

    let plan = make_plan(&FAMILIES);
    let mut results = make_results(&plan, &BTreeMap::new())?;
    results["rows"] = Value::Array(vec![Value::Null; MAX_ROWS + 1]);
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("rows"), "{message}");
    Ok(())
}

#[test]
fn marker_scan_refuses_trees_past_its_node_budget() -> TestResult {
    let mut plan = make_plan(&FAMILIES);
    plan["cases"]["sales-name"] = Value::Array(vec![Value::Null; 600_000]);
    let results = make_results(&plan, &BTreeMap::new())?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("scan is too large"), "{message}");
    Ok(())
}

#[test]
fn reserved_decimal_marker_is_refused() -> TestResult {
    let mut plan = make_plan(&FAMILIES);
    let results = make_results(&plan, &BTreeMap::new())?;
    set_case(
        &mut plan,
        "sales-format",
        "want",
        json!({"__hermes_evolve_decimal__": "1"}),
    )?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("reserved decimal marker"), "{message}");
    Ok(())
}

#[test]
fn python_whitespace_is_honoured() -> TestResult {
    let got = run_with(&edit_overrides(&BTreeMap::new(), &[("format", "\u{1c}")]))?;
    assert_eq!(
        got["arms"]["edit"]["unchanged"]["sales-format"].as_str(),
        Some("no answer")
    );

    let mut plan = make_plan(&FAMILIES);
    let results = make_results(&plan, &BTreeMap::new())?;
    set_case(&mut plan, "sales-format", "family", Value::from("\u{1c}"))?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("case needs a family"), "{message}");

    let mut plan = make_plan(&FAMILIES);
    plan["terms"] = json!(["---"]);
    let results = make_results(&plan, &BTreeMap::new())?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("terms"), "{message}");

    let mut plan = make_plan(&FAMILIES);
    let results = make_results(&plan, &BTreeMap::new())?;
    set_case(&mut plan, "sales-archive", "pair", Value::from(" "))?;
    let message = refusal(&plan, &texts(), &results)?;
    assert!(message.contains("pair must be a name"), "{message}");
    Ok(())
}

#[test]
fn comparisons_sharpens_the_exact_sign_test() -> TestResult {
    let mut plan = make_plan(&FAMILIES);
    plan["comparisons"] = Value::from(20);
    let got = run_plan(&plan, &BTreeMap::new())?;
    assert_eq!(got["decision"].as_str(), Some("hold"));
    assert!(has_reason(&got, "too few families changed")?);
    assert_eq!(got["p"].as_f64(), Some(1.0 / 64.0));
    Ok(())
}

#[test]
fn untested_kinds_are_reported_in_reference_order() -> TestResult {
    let mut plan = make_plan(&FAMILIES);
    let cases = plan["cases"]
        .as_object_mut()
        .ok_or_else(|| failure("expected cases"))?;
    let removed: Vec<String> = cases
        .keys()
        .filter(|name| name.ends_with("-format") || name.ends_with("-format-asked"))
        .cloned()
        .collect();
    for name in removed {
        cases.remove(&name);
    }
    let results = make_results(&plan, &BTreeMap::new())?;
    let got = compare(&plan, &texts(), &results)?;
    let untested: Vec<&str> = got["untested"]
        .as_array()
        .ok_or_else(|| failure("expected untested"))?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(untested, vec!["retire"]);
    Ok(())
}
