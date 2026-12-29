//! Contracts for required top-level JSON field omission controls.

use std::collections::BTreeMap;

use hermes_evolve_verification::VerificationError;
use hermes_evolve_verification::grader_controls::{FIELD_SCOPE, bad_answers, check_report};
use serde_json::{Map, Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn cell(good: &[&str]) -> Value {
    json!({"good": good, "header": 0, "notice": ["fields"], "bad": {}})
}

fn refusal(cell: &Value) -> TestResult<VerificationError> {
    match bad_answers(cell) {
        Ok(answers) => Err(format!("invalid field control was accepted: {answers:?}").into()),
        Err(error) => Ok(error),
    }
}

#[test]
fn json_fields_probe_valid_single_omissions_without_reformatting() -> TestResult {
    let source = r#"{"label":"a,b}","precision":1.234567890123456789,"note":null}"#;
    let result = bad_answers(&cell(&[source, r#"{"note":null,"label":"a,b}"}"#]))?;
    assert_eq!(
        result,
        vec![
            (
                "field 1 missing".to_owned(),
                r#"{"precision":1.234567890123456789,"note":null}"#.to_owned(),
            ),
            (
                "field 3 missing".to_owned(),
                r#"{"label":"a,b}","precision":1.234567890123456789}"#.to_owned(),
            ),
        ]
    );
    assert!(result.iter().all(|(label, _)| !label.contains("label")));
    assert_eq!(
        bad_answers(&cell(&[r#"{"only":1}"#]))?,
        vec![("field 1 missing".to_owned(), "{}".to_owned())]
    );
    Ok(())
}

#[test]
fn json_fields_refuse_specific_invalid_inputs() -> TestResult {
    let cases = [
        (r#"{"x":1,"x":2}"#, "duplicate JSON key"),
        ("{}", "no fields edit"),
        ("[]", "fields requires JSON objects"),
        (r#"{"x":NaN}"#, "expected standard JSON numbers"),
        (r#"{"x":Infinity}"#, "expected standard JSON numbers"),
        (r#"{"x":-Infinity}"#, "expected standard JSON numbers"),
    ];
    for (source, reason) in cases {
        let error = refusal(&cell(&[source]))?;
        assert!(error.to_string().contains(reason), "{error}: {reason}");
    }
    let error = refusal(&cell(&["not json"]))?;
    assert!(matches!(&error, VerificationError::Parse(_)), "{error:?}");
    let malformed_unicode = refusal(&cell(&["é"]))?;
    assert!(matches!(&malformed_unicode, VerificationError::Parse(_)));
    Ok(())
}

#[test]
fn fields_require_a_zero_header_and_a_nonempty_omission() -> TestResult {
    let mut nonzero = cell(&[r#"{"x":1}"#]);
    nonzero["header"] = json!(1);
    assert!(refusal(&nonzero)?.to_string().contains("header 0"));
    let accepted = cell(&[r#"{"x":1}"#, "{}"]);
    assert_eq!(
        refusal(&accepted)?.to_string(),
        "no fields edit can be made from the first good answer"
    );
    Ok(())
}

#[test]
fn field_scanning_preserves_nested_values_escapes_and_whitespace() -> TestResult {
    let source =
        " { \"a\\\"b\" : {\"text\":\"},]\", \"items\":[1,true,null]},\n \"n\" : -0.25e+2 } ";
    let answers = bad_answers(&cell(&[source]))?;
    assert_eq!(answers.len(), 2);
    assert_eq!(answers[0].0, "field 1 missing");
    assert_eq!(answers[0].1, " {\n \"n\" : -0.25e+2 } ");
    assert_eq!(answers[1].0, "field 2 missing");
    assert_eq!(
        answers[1].1,
        " { \"a\\\"b\" : {\"text\":\"},]\", \"items\":[1,true,null]} } "
    );
    for (_, answer) in answers {
        serde_json::from_str::<Value>(&answer)?;
    }
    Ok(())
}

#[test]
fn good_object_matching_uses_json_semantics_and_numeric_types() -> TestResult {
    let omitted = bad_answers(&cell(&[
        r#"{"integer":1,"decimal":1.00,"flag":true}"#,
        r#"{"decimal":1.0,"flag":true}"#,
        r#"{"integer":1,"flag":true}"#,
    ]))?;
    assert_eq!(omitted.len(), 1);
    assert_eq!(omitted[0].0, "field 3 missing");

    let different_type = bad_answers(&cell(&[r#"{"remove":0,"keep":1}"#, r#"{"keep":1.0}"#]))?;
    assert_eq!(different_type.len(), 2);
    Ok(())
}

fn plan() -> Value {
    let mut families = Map::new();
    for index in 0..6_u64 {
        let mut member = Map::new();
        member.insert(format!("t{index}"), json!(["new"]));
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
        "families": families,
        "repeats": 1,
        "max_requests": 20,
        "max_attempts": 2,
        "min_gain_points": 1,
    })
}

#[test]
fn field_scope_reports_remain_valid_campaign_controls() -> TestResult {
    let plan = plan();
    let covered: BTreeMap<String, Value> = (0..6_u64)
        .map(|index| (format!("t{index}"), json!(["new"])))
        .collect();
    let report = json!({
        "scope": FIELD_SCOPE,
        "decision": "sees_listed_faults",
        "grader_runs": 4,
        "missed": [],
        "rejected": [],
        "covered": covered,
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "controls_sha256": "f".repeat(64),
    });
    check_report(&report, &plan)?;
    Ok(())
}
