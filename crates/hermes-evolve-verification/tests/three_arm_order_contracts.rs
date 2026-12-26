//! Command contracts for three-arm execution-order checks.

use std::collections::BTreeMap;

use hermes_evolve_verification::cli::{CliOutcome, CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::json::parse_unique;
use serde_json::{Value, json};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
type TestResult = AnyResult<()>;

const ABC: [&str; 3] = ["A", "B", "C"];
const ACB: [&str; 3] = ["A", "C", "B"];
const BAC: [&str; 3] = ["B", "A", "C"];
const BCA: [&str; 3] = ["B", "C", "A"];
const CAB: [&str; 3] = ["C", "A", "B"];
const CBA: [&str; 3] = ["C", "B", "A"];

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
    let entries = text.map_or_else(Vec::new, |text| vec![("plan.json", text)]);
    let transport = MemoryTransport::new(&entries);
    run_with_transport(&arguments(&["three-arm-order", "plan.json"]), &transport)
}

fn panel_on(route: &str, orders: &[[&str; 3]]) -> Value {
    let mut rows = Vec::new();
    for (index, order) in orders.iter().enumerate() {
        for arm in order {
            rows.push(json!([index.to_string(), route, arm]));
        }
    }
    json!({"rows": rows, "losses": 1})
}

fn panel(orders: &[[&str; 3]]) -> Value {
    panel_on("route", orders)
}

fn rows(panel: &Value) -> AnyResult<Vec<Value>> {
    panel
        .get("rows")
        .and_then(Value::as_array)
        .cloned()
        .ok_or_else(|| "missing rows".into())
}

fn execute_panel(panel: &Value) -> AnyResult<CliOutcome> {
    let text = serde_json::to_string(panel)?;
    Ok(execute(Some(&text)))
}

fn assert_malformed(outcome: &CliOutcome) {
    assert_eq!(outcome.exit_code, 2, "stderr: {}", outcome.stderr);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure:"));
}

#[test]
fn order_cli_matches_reference_distances_and_statuses() -> TestResult {
    let repeated = [ABC, BCA, CAB]
        .into_iter()
        .cycle()
        .take(6)
        .collect::<Vec<_>>();
    for (orders, status, distance) in [
        (repeated, 0, 2),
        (vec![ABC, BCA, CAB, ACB], 1, 1),
        (vec![ABC, ACB, BAC, BCA], 1, 0),
    ] {
        let outcome = execute_panel(&panel(&orders))?;
        assert_eq!(outcome.exit_code, status, "stderr: {}", outcome.stderr);
        assert_eq!(outcome.stderr, "");
        let report = parse_unique(&outcome.stdout)?;
        assert_eq!(
            report
                .get("routes")
                .and_then(|routes| routes.get("route"))
                .and_then(|route| route.get("distance"))
                .and_then(Value::as_u64),
            Some(distance)
        );
        assert_eq!(
            report.get("robust").and_then(Value::as_bool),
            Some(status == 0)
        );
        if status == 0 {
            assert_eq!(
                outcome.stdout,
                "{\"identified\": true, \"losses\": 1, \"robust\": true, \"routes\": {\"route\": {\"blocks\": 6, \"distance\": 2}}}\n"
            );
        }
    }

    let complete = execute_panel(&panel(&[ABC, ACB, BAC, BCA, CAB, CBA]))?;
    assert_eq!(complete.exit_code, 0);
    assert_eq!(
        parse_unique(&complete.stdout)?
            .get("identified")
            .and_then(Value::as_bool),
        Some(true)
    );
    assert_malformed(&execute_panel(&panel(&[["A", "A", "B"]]))?);
    Ok(())
}

#[test]
fn malformed_inputs_and_read_errors_exit_two() -> TestResult {
    let mut incomplete = rows(&panel(&[ABC]))?;
    incomplete.push(json!(["1", "route", "A"]));
    incomplete.push(json!(["1", "route", "B"]));
    let mut repeated = rows(&panel(&[ABC]))?;
    repeated.extend(repeated.clone());
    let mut mismatched = rows(&panel(&[ABC, ACB, BAC, BCA, CAB, CBA]))?;
    mismatched.extend(rows(&panel_on("other", &[ABC; 6]))?);
    mismatched.truncate(mismatched.len().saturating_sub(3));

    for invalid in [
        panel(&[]),
        json!({"rows": incomplete, "losses": 1}),
        panel(&[ABC, ["B", "C", "D"]]),
        json!({"rows": rows(&panel(&[ABC]))?, "losses": true}),
        json!({"rows": repeated, "losses": 1}),
        json!({"rows": mismatched, "losses": 1}),
    ] {
        assert_malformed(&execute_panel(&invalid)?);
    }
    for losses in [json!(false), json!(-1), json!(1.0), json!("1"), Value::Null] {
        assert_malformed(&execute_panel(&json!({
            "rows": rows(&panel(&[ABC]))?,
            "losses": losses
        }))?);
    }
    for raw in [
        r#"{"rows":[],"rows":[],"losses":1}"#,
        "[]",
        r#"{"losses":1}"#,
        r#"{"losses":18446744073709551616,"rows":[]}"#,
        "{",
    ] {
        assert_malformed(&execute(Some(raw)));
    }
    assert_malformed(&execute(None));
    Ok(())
}
