//! Contracts for selection benchmark position and order-shortcut audits.

use std::collections::BTreeMap;

use hermes_evolve_verification::cli::{CliOutcome, CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::json::parse_unique;
use hermes_evolve_verification::selection_order;
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

struct MemoryTransport {
    files: BTreeMap<String, String>,
}

impl MemoryTransport {
    fn new(entries: &[(&str, &str)]) -> Self {
        let files = entries
            .iter()
            .map(|(path, text)| ((*path).to_owned(), (*text).to_owned()))
            .collect();
        Self { files }
    }
}

impl CliTransport for MemoryTransport {
    fn read(&self, path: &str) -> VResult<String> {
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

fn arguments(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn execute(text: Option<&str>) -> CliOutcome {
    let entries = text.map_or_else(Vec::new, |text| vec![("panel.json", text)]);
    let transport = MemoryTransport::new(&entries);
    run_with_transport(&arguments(&["selection-order", "panel.json"]), &transport)
}

fn execute_panel(panel: &Value) -> TestResult<CliOutcome> {
    let text = serde_json::to_string(panel)?;
    Ok(execute(Some(&text)))
}

fn assert_malformed(outcome: &CliOutcome) {
    assert_eq!(outcome.exit_code, 2, "stderr: {}", outcome.stderr);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure:"));
}

fn case(family: &str, items: &[&str], selected: &[&str]) -> Value {
    json!({"family": family, "items": items, "selected": selected})
}

/// A family of `items` unique IDs whose example positions and evaluation both
/// select the first `selected` of them.
fn wide_case(family: &str, items: usize, selected: usize) -> Value {
    let ids: Vec<String> = (0..items).map(|index| format!("i{index}")).collect();
    json!({"family": family, "items": &ids, "selected": &ids[..selected]})
}

/// Bits of the `expected_shuffled_hits` field of an audit report.
fn expected_bits(examples: &Value, evaluations: &Value) -> TestResult<u64> {
    let report = selection_order::audit(examples, evaluations)?;
    Ok(float(&report, "expected_shuffled_hits")?.to_bits())
}

fn permutations<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    fn visit<T: Clone>(current: &mut Vec<T>, left: &mut Vec<T>, output: &mut Vec<Vec<T>>) {
        if left.is_empty() {
            output.push(current.clone());
            return;
        }
        for index in 0..left.len() {
            let value = left.remove(index);
            current.push(value.clone());
            visit(current, left, output);
            current.pop();
            left.insert(index, value);
        }
    }
    let mut output = Vec::new();
    visit(&mut Vec::new(), &mut items.to_vec(), &mut output);
    output
}

fn unsigned(report: &Value, key: &str) -> TestResult<u64> {
    report
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing unsigned field {key}").into())
}

fn float(report: &Value, key: &str) -> TestResult<f64> {
    report
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("missing float field {key}").into())
}

fn with_fields(base: &Value, overrides: &Value) -> TestResult<Value> {
    let Some(mut object) = base.as_object().cloned() else {
        return Err("base case is not an object".into());
    };
    let Some(fields) = overrides.as_object() else {
        return Err("overrides are not an object".into());
    };
    for (key, value) in fields {
        object.insert(key.clone(), value.clone());
    }
    Ok(Value::Object(object))
}

#[test]
fn exhaustive_shuffle_and_unchanged_input() -> TestResult {
    let seed = case("a", &["x", "y", "z"], &["x", "z"]);
    let rows: Vec<Value> = permutations(&["1", "2", "3", "4"])
        .into_iter()
        .map(|order| case("a", &order, &["1", "3"]))
        .collect();
    let before = rows[0].clone();
    let report = selection_order::audit(&json!([seed.clone()]), &Value::Array(rows.clone()))?;
    assert_eq!(unsigned(&report, "cases")?, 24);
    assert_eq!(unsigned(&report, "hits")?, 4);
    assert_eq!(unsigned(&report, "reversed_hits")?, 4);
    assert_eq!(unsigned(&report, "trivial_targets")?, 0);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 4);
    assert!((float(&report, "expected_shuffled_hits")? - 4.0).abs() < 1e-12);
    assert_eq!(rows[0], before);

    let short = case("a", &["1"], &["1"]);
    let report = selection_order::audit(&json!([seed]), &json!([short]))?;
    assert_eq!(unsigned(&report, "trivial_targets")?, 1);
    assert_eq!(unsigned(&report, "hits")?, 1);
    Ok(())
}

#[test]
fn invalid_panels_fail_without_printing_ids() -> TestResult {
    let seed = case("a", &["x"], &["x"]);
    let examples = json!([seed.clone()]);
    for bad in [
        json!({"items": ["x", "x"]}),
        json!({"selected": ["secret"]}),
        json!({"family": "b"}),
        json!({"selected": ["x", "x"]}),
        json!({"items": "x"}),
    ] {
        let row = with_fields(&seed, &bad)?;
        let Err(error) = selection_order::audit(&examples, &json!([row])) else {
            return Err(format!("accepted invalid evaluation: {bad}").into());
        };
        assert!(
            !error.to_string().contains("secret"),
            "error echoed an ID: {error}"
        );
    }
    let Err(error) = selection_order::audit(&json!([seed.clone(), seed.clone()]), &json!([seed]))
    else {
        return Err("accepted a duplicate example family".into());
    };
    assert!(error.to_string().contains("exactly one example"));
    Ok(())
}

#[test]
fn malformed_rows_and_unmatched_families_are_rejected() -> TestResult {
    let seed = case("a", &["x", "y"], &["x"]);
    let examples = json!([seed.clone()]);
    let invalid_rows = [
        Value::Null,
        json!([]),
        json!({}),
        json!({"family": "a", "items": ["x", "y"]}),
        json!({"family": "a", "items": ["x", "y"], "selected": ["x"], "extra": 1}),
        json!({"family": "a", "items": [], "selected": []}),
        json!({"family": "", "items": ["x"], "selected": ["x"]}),
        json!({"family": 1, "items": ["x"], "selected": ["x"]}),
        json!({"family": "a", "items": ["x", 1], "selected": ["x"]}),
        json!({"family": "a", "items": ["x", ""], "selected": ["x"]}),
        json!({"family": "a", "items": ["x", "x"], "selected": ["x"]}),
        json!({"family": "a", "items": ["x", "y"], "selected": ["z"]}),
        json!({"family": "a", "items": ["x", "y"], "selected": ["x", "x"]}),
    ];
    for row in invalid_rows {
        if selection_order::audit(&json!([row.clone()]), &examples).is_ok() {
            return Err(format!("accepted invalid example: {row}").into());
        }
        if selection_order::audit(&examples, &json!([row.clone()])).is_ok() {
            return Err(format!("accepted invalid evaluation: {row}").into());
        }
    }

    for invalid in [json!([]), Value::Null, json!({}), json!("cases")] {
        assert!(
            selection_order::audit(&invalid, &examples).is_err(),
            "accepted invalid examples: {invalid}"
        );
        assert!(
            selection_order::audit(&examples, &invalid).is_err(),
            "accepted invalid evaluations: {invalid}"
        );
    }

    let mismatch = case("b", &["x"], &["x"]);
    let Err(error) = selection_order::audit(&examples, &json!([mismatch])) else {
        return Err("accepted an evaluation family without an example".into());
    };
    assert!(error.to_string().contains("Missing example"));
    Ok(())
}

#[test]
fn empty_and_complete_targets_are_trivial() -> TestResult {
    let examples = json!([case("a", &["a", "b"], &[])]);
    let evaluations = json!([
        case("a", &["a", "b"], &[]),
        case("a", &["a", "b"], &["a", "b"])
    ]);
    let report = selection_order::audit(&examples, &evaluations)?;
    assert_eq!(unsigned(&report, "cases")?, 2);
    assert_eq!(unsigned(&report, "hits")?, 1);
    assert_eq!(unsigned(&report, "reversed_hits")?, 1);
    assert_eq!(unsigned(&report, "trivial_targets")?, 2);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 0);
    assert!((float(&report, "expected_shuffled_hits")? - 1.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn shorter_lists_skip_missing_positions_and_recompute_chance() -> TestResult {
    let examples = json!([case("a", &["a", "b", "c", "d"], &["a", "d"])]);
    let evaluations = json!([
        case("a", &["a", "b"], &["a"]),
        case("a", &["a", "b"], &["a", "b"]),
        case("a", &["a", "b", "c"], &["a"]),
        case("a", &["a", "b", "c", "d"], &["a", "d"])
    ]);
    let report = selection_order::audit(&examples, &evaluations)?;
    assert_eq!(unsigned(&report, "cases")?, 4);
    assert_eq!(unsigned(&report, "hits")?, 3);
    assert_eq!(unsigned(&report, "reversed_hits")?, 1);
    assert_eq!(unsigned(&report, "trivial_targets")?, 1);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 3);
    assert!((float(&report, "expected_shuffled_hits")? - 1.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn selection_order_does_not_matter_and_forward_reverse_ties_are_counted() -> TestResult {
    let examples = json!([case("a", &["a", "b", "c", "d"], &["a", "b"])]);
    let evaluations = json!([
        case("a", &["a", "b", "c", "d"], &["b", "a"]),
        case("a", &["a", "b", "c", "d"], &["d", "c"])
    ]);
    let report = selection_order::audit(&examples, &evaluations)?;
    assert_eq!(unsigned(&report, "cases")?, 2);
    assert_eq!(unsigned(&report, "hits")?, 1);
    assert_eq!(unsigned(&report, "reversed_hits")?, 1);
    assert_eq!(unsigned(&report, "trivial_targets")?, 0);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 1);
    assert!((float(&report, "expected_shuffled_hits")? - 1.0 / 3.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn non_order_only_genuine_improvements_are_not_counted_as_shortcuts() -> TestResult {
    let examples = json!([case("a", &["draft", "chosen", "other"], &["draft"])]);
    let genuine = json!([
        case("a", &["draft", "chosen", "other"], &["chosen"]),
        case("a", &["other", "chosen", "draft"], &["chosen"])
    ]);
    let report = selection_order::audit(&examples, &genuine)?;
    assert_eq!(unsigned(&report, "hits")?, 0);
    assert_eq!(unsigned(&report, "reversed_hits")?, 0);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 0);
    assert!((float(&report, "expected_shuffled_hits")? - 2.0 / 3.0).abs() < 1e-12);

    let shortcut = json!([
        case("a", &["draft", "chosen", "other"], &["draft"]),
        case("a", &["other", "chosen", "draft"], &["other"])
    ]);
    let report = selection_order::audit(&examples, &shortcut)?;
    assert_eq!(unsigned(&report, "hits")?, 2);
    assert_eq!(unsigned(&report, "reversed_hits")?, 0);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 2);
    Ok(())
}

#[test]
fn whitespace_ids_and_families_are_literal_and_not_trimmed() -> TestResult {
    let examples = json!([case(" ", &[" ", "  "], &[" "])]);
    let evaluations = json!([case(" ", &[" ", "  "], &[" "])]);
    let report = selection_order::audit(&examples, &evaluations)?;
    assert_eq!(unsigned(&report, "hits")?, 1);
    assert_eq!(unsigned(&report, "reversed_hits")?, 0);
    assert_eq!(unsigned(&report, "trivial_targets")?, 0);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 1);
    Ok(())
}

#[test]
fn panel_entry_point_requires_exactly_examples_and_evaluations() -> TestResult {
    let panel = json!({
        "examples": [case("a", &["x", "y"], &["x"])],
        "evaluations": [case("a", &["x", "y"], &["x"])]
    });
    let report = selection_order::audit_panel(&panel)?;
    assert_eq!(unsigned(&report, "hits")?, 1);
    for invalid in [
        Value::Null,
        json!([]),
        json!({}),
        json!({"examples": []}),
        json!({"examples": [], "evaluations": [], "extra": 1}),
        json!({"examples": "x", "evaluations": []}),
    ] {
        assert!(
            selection_order::audit_panel(&invalid).is_err(),
            "accepted invalid panel: {invalid}"
        );
    }
    Ok(())
}

#[test]
fn cli_reports_aggregates_and_rejects_malformed_panels() -> TestResult {
    let panel = json!({
        "examples": [case("a", &["x", "y"], &["x"])],
        "evaluations": [
            case("a", &["x", "y"], &["x"]),
            case("a", &["y", "x"], &["x"])
        ]
    });
    let outcome = execute_panel(&panel)?;
    assert_eq!(outcome.exit_code, 0, "stderr: {}", outcome.stderr);
    assert_eq!(outcome.stderr, "");
    let report = parse_unique(&outcome.stdout)?;
    assert_eq!(unsigned(&report, "cases")?, 2);
    assert_eq!(unsigned(&report, "hits")?, 1);
    assert_eq!(unsigned(&report, "reversed_hits")?, 1);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 1);
    assert!((float(&report, "expected_shuffled_hits")? - 1.0).abs() < 1e-12);
    assert_eq!(
        outcome.stdout,
        "{\"cases\": 2, \"expected_shuffled_hits\": 1.0, \"hits\": 1, \"nontrivial_hits\": 1, \"reversed_hits\": 1, \"trivial_targets\": 0}\n"
    );

    for invalid in [
        json!({"examples": [], "evaluations": []}),
        json!({"examples": [case("a", &["x"], &["x"])]}),
        json!({"examples": [case("a", &["x"], &["x"])], "evaluations": [], "extra": 1}),
        json!({"examples": "x", "evaluations": []}),
    ] {
        assert_malformed(&execute_panel(&invalid)?);
    }
    assert_malformed(&execute(None));
    assert_malformed(&execute(Some(
        r#"{"examples":[],"examples":[],"evaluations":[]}"#,
    )));
    Ok(())
}

#[test]
fn expected_hits_round_once_to_the_python_fsum_bits() -> TestResult {
    // `math.fsum([1 / math.comb(57, 25)])` rounds once to this value. Rounding
    // the binomial coefficient to a float before dividing lands one unit lower.
    let examples = json!([wide_case("wide", 57, 25)]);
    let evaluations = json!([wide_case("wide", 57, 25)]);
    assert_eq!(
        expected_bits(&examples, &evaluations)?,
        0x3c9d_071b_8759_63ed
    );
    // A chance below the smallest normal value is the subnormal nearest the
    // exact reciprocal instead of flushing to zero.
    let examples = json!([wide_case("wide", 1075, 537)]);
    let evaluations = json!([wide_case("wide", 1075, 537)]);
    assert_eq!(
        expected_bits(&examples, &evaluations)?,
        0x0000_0000_0000_0015
    );
    let report = selection_order::audit(&examples, &evaluations)?;
    assert_eq!(unsigned(&report, "hits")?, 1);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 1);
    Ok(())
}

#[test]
fn expected_hits_sum_already_rounded_chances_exactly_once() -> TestResult {
    // Python rounds each `1 / math.comb(n, k)` to a float and lets `math.fsum`
    // round the exact sum of those floats once: `math.fsum([t, t, t])` for the
    // first chance, `math.fsum([s, s])` for the subnormal one.
    let examples = json!([wide_case("wide", 57, 25)]);
    let evaluations = json!([
        wide_case("wide", 57, 25),
        wide_case("wide", 57, 25),
        wide_case("wide", 57, 25)
    ]);
    assert_eq!(
        expected_bits(&examples, &evaluations)?,
        0x3cb5_c554_a583_0af2
    );
    let examples = json!([wide_case("wide", 1075, 537)]);
    let evaluations = json!([wide_case("wide", 1075, 537), wide_case("wide", 1075, 537)]);
    assert_eq!(
        expected_bits(&examples, &evaluations)?,
        0x0000_0000_0000_002a
    );
    Ok(())
}

#[test]
fn cli_prints_expected_hits_with_their_last_bit_intact() -> TestResult {
    // `math.fsum([t, s, t])` for the two chances above.
    let panel = json!({
        "examples": [wide_case("wide_a", 57, 25), wide_case("wide_b", 1075, 537)],
        "evaluations": [
            wide_case("wide_a", 57, 25),
            wide_case("wide_b", 1075, 537),
            wide_case("wide_a", 57, 25)
        ]
    });
    let outcome = execute_panel(&panel)?;
    assert_eq!(outcome.exit_code, 0, "stderr: {}", outcome.stderr);
    let report = parse_unique(&outcome.stdout)?;
    assert_eq!(unsigned(&report, "cases")?, 3);
    assert_eq!(unsigned(&report, "hits")?, 3);
    assert_eq!(unsigned(&report, "nontrivial_hits")?, 3);
    assert_eq!(
        float(&report, "expected_shuffled_hits")?.to_bits(),
        0x3cad_071b_8759_63ed
    );
    assert!(
        outcome
            .stdout
            .contains("\"expected_shuffled_hits\": 2.014205733088008e-16"),
        "{}",
        outcome.stdout
    );

    // The subnormal chance survives the JSON round trip as well.
    let panel = json!({
        "examples": [wide_case("wide", 1075, 537)],
        "evaluations": [wide_case("wide", 1075, 537)]
    });
    let outcome = execute_panel(&panel)?;
    assert_eq!(outcome.exit_code, 0, "stderr: {}", outcome.stderr);
    let report = parse_unique(&outcome.stdout)?;
    assert_eq!(
        float(&report, "expected_shuffled_hits")?.to_bits(),
        0x0000_0000_0000_0015
    );
    assert!(
        outcome
            .stdout
            .contains("\"expected_shuffled_hits\": 1.04e-322"),
        "{}",
        outcome.stdout
    );
    Ok(())
}
