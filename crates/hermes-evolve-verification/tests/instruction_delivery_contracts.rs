//! Integration contracts for per-decision skill delivery evidence.

#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::cell::RefCell;
use std::collections::BTreeMap;

use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::error::Result as VResult;
use hermes_evolve_verification::error::VerificationError;
use hermes_evolve_verification::harness;
use hermes_evolve_verification::json::parse_unique;
use serde_json::{Value, json};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Result string used by the reference regression fixture.
const TEXT: &str = "Use sentence case.";

/// Captured result of one CLI invocation.
struct Run {
    /// Process exit code.
    code: i32,
    /// Captured standard output.
    stdout: String,
    /// Parsed standard output, when present.
    output: Option<Value>,
    /// Captured standard error.
    stderr: String,
}

/// Bounded in-memory transport for the command surface.
struct MemoryTransport {
    /// File bytes keyed by path.
    files: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl MemoryTransport {
    /// Build a transport from UTF-8 entries.
    fn new(entries: &[(&str, &str)]) -> Self {
        let files = entries
            .iter()
            .map(|(path, text)| ((*path).to_owned(), text.as_bytes().to_vec()))
            .collect();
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
            .map_err(|_| VerificationError::Value("invalid utf-8".to_owned()))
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

/// Ledger and base capture shared by one reference fixture.
struct Fixture {
    /// Approved dispatch ledger value.
    ledger: Value,
    /// Base capture value before per-run updates.
    capture: Value,
}

impl Fixture {
    /// Apply replacement fields to a copy of the base capture.
    fn capture_with(&self, updates: &Value) -> Result<Value, Box<dyn std::error::Error>> {
        let mut capture = self.capture.clone();
        if let Some(update_object) = updates.as_object() {
            let Some(target) = capture.as_object_mut() else {
                return fail("capture is not an object");
            };
            for (key, value) in update_object {
                target.insert(key.clone(), value.clone());
            }
        }
        Ok(capture)
    }
}

/// Build a boxed validation error for a failed test helper precondition.
fn failure(message: &str) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.to_owned(),
    ))
}

/// Build a validation error for a failed test helper precondition.
fn fail<T>(message: &str) -> Result<T, Box<dyn std::error::Error>> {
    Err(failure(message))
}

/// Convert a command-line argument list.
fn arguments(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

/// Clone an object and replace one field.
fn with_field(
    value: &Value,
    key: &str,
    replacement: Value,
) -> Result<Value, Box<dyn std::error::Error>> {
    let mut value = value.clone();
    let Some(object) = value.as_object_mut() else {
        return fail("expected an object");
    };
    object.insert(key.to_owned(), replacement);
    Ok(value)
}

/// Clone an object and remove one field.
fn without_field(value: &Value, key: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let mut value = value.clone();
    let Some(object) = value.as_object_mut() else {
        return fail("expected an object");
    };
    object.remove(key);
    Ok(value)
}

/// Execute one invocation from exact document text.
fn execute_text(
    ledger_text: &str,
    capture_text: &str,
    pin: &str,
) -> Result<Run, Box<dyn std::error::Error>> {
    let transport =
        MemoryTransport::new(&[("ledger.json", ledger_text), ("capture.json", capture_text)]);
    let outcome = run_with_transport(
        &arguments(&[
            "instruction-delivery",
            "ledger.json",
            "capture.json",
            "--sha256",
            pin,
        ]),
        &transport,
    );
    let output = if outcome.stdout.is_empty() {
        None
    } else {
        Some(parse_unique(&outcome.stdout)?)
    };
    Ok(Run {
        code: outcome.exit_code,
        stdout: outcome.stdout,
        output,
        stderr: outcome.stderr,
    })
}

/// Execute one invocation from JSON values, optionally overriding the pin.
fn execute_documents(
    ledger: &Value,
    capture: &Value,
    pin: Option<&str>,
) -> Result<Run, Box<dyn std::error::Error>> {
    let ledger_text = serde_json::to_string(ledger)?;
    let capture_text = serde_json::to_string(capture)?;
    let pin = match pin {
        Some(pin) => pin.to_owned(),
        None => harness::sha256(ledger_text.as_bytes()),
    };
    execute_text(&ledger_text, &capture_text, &pin)
}

/// Execute the fixture with replacement capture fields.
fn run_fixture(fixture: &Fixture, updates: &Value) -> Result<Run, Box<dyn std::error::Error>> {
    let capture = fixture.capture_with(updates)?;
    execute_documents(&fixture.ledger, &capture, None)
}

/// Execute the fixture and require one exit code.
fn run_code(
    fixture: &Fixture,
    updates: &Value,
    expected: i32,
) -> Result<Option<Value>, Box<dyn std::error::Error>> {
    let run = run_fixture(fixture, updates)?;
    assert_eq!(run.code, expected, "unexpected stderr: {}", run.stderr);
    assert!(!run.stdout.contains(TEXT), "raw result text leaked");
    Ok(run.output)
}

/// Require a successful parse of structured output.
fn require_output(output: Option<Value>) -> Result<Value, Box<dyn std::error::Error>> {
    output.ok_or_else(|| failure("expected structured output"))
}

/// Read one integer count from a result object.
fn count_of(output: &Value, key: &str) -> Option<u64> {
    output.get(key).and_then(Value::as_u64)
}

/// Build the reference fixture from the upstream regression.
fn base_fixture() -> Fixture {
    let args = json!({"name": "style"});
    let digest = harness::sha256(TEXT.as_bytes());
    let ledger = json!({
        "case": "demo",
        "model": "model",
        "provider": "fixture",
        "decision": 3,
        "rules": {"title": ["c1"]},
        "calls": [{
            "id": "c1",
            "batch": 1,
            "args": args.clone(),
            "sha256": digest,
        }],
    });
    let capture = json!({
        "case": "demo",
        "model": "model",
        "provider": "fixture",
        "decision": 3,
        "receipts": [{"id": "c1", "batch": 1, "text": TEXT}],
        "events": [
            {"id": "c1", "kind": "call", "tool": "skill_view", "args": args},
            {"id": "c1", "kind": "result", "text": TEXT},
        ],
    });
    Fixture { ledger, capture }
}

#[test]
fn decision_bound_delivery_matches_reference() -> TestResult {
    let mut fixture = base_fixture();
    let base_events = fixture
        .capture
        .get("events")
        .and_then(Value::as_array)
        .ok_or("missing base events")?
        .clone();
    let base_receipt = fixture
        .capture
        .get("receipts")
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
        .ok_or("missing base receipt")?
        .clone();
    let call = base_events.first().ok_or("missing base call")?.clone();
    let result = base_events.get(1).ok_or("missing base result")?.clone();

    let output = require_output(run_code(&fixture, &json!({}), 0)?)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("evidence_only")
    );
    assert_eq!(count_of(&output, "available"), Some(1));
    assert_eq!(count_of(&output, "unknown"), Some(0));
    assert_eq!(count_of(&output, "not_exact"), Some(0));

    let output = require_output(run_code(&fixture, &json!({"events": null}), 1)?)?;
    assert_eq!(count_of(&output, "unknown"), Some(1));

    let variants = [
        json!([result.clone(), call.clone()]),
        json!([call.clone(), result.clone(), call.clone(), result.clone()]),
        json!([call.clone(), with_field(&result, "text", json!("Use"))?,]),
        json!([
            with_field(&call, "args", json!({"name": "other"}))?,
            result.clone(),
        ]),
    ];
    for events in variants {
        let output = require_output(run_code(&fixture, &json!({"events": events}), 1)?)?;
        assert_eq!(count_of(&output, "not_exact"), Some(1));
    }

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": [with_field(&base_receipt, "batch", json!(3))?]}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let other_receipt = with_field(&base_receipt, "id", json!("other"))?;
    let other_events = json!([
        with_field(&call, "id", json!("other"))?,
        with_field(&result, "id", json!("other"))?,
    ]);
    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": [other_receipt], "events": other_events}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let output = require_output(run_code(
        &fixture,
        &json!({"events": [call.clone(), with_field(&result, "is_error", json!(true))?]}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": [base_receipt.clone(), base_receipt.clone()]}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    assert_eq!(run_code(&fixture, &json!({"case": "other"}), 2)?, None);
    assert_eq!(run_code(&fixture, &json!({"decision": true}), 2)?, None);

    let reference_args = json!({"name": "style", "file_path": "references/x.md"});
    let child_call = json!({
        "id": "c2",
        "batch": 2,
        "args": reference_args.clone(),
        "sha256": harness::sha256(TEXT.as_bytes()),
        "owner": "c1",
    });
    fixture
        .ledger
        .get_mut("calls")
        .and_then(Value::as_array_mut)
        .ok_or("missing ledger calls")?
        .push(child_call);
    fixture.ledger["rules"] = json!({"title": ["c2"]});
    let child_events = [
        json!({
            "id": "c2",
            "kind": "call",
            "tool": "skill_view",
            "args": reference_args,
        }),
        json!({"id": "c2", "kind": "result", "text": TEXT}),
    ];
    let child_receipt = with_field(
        &with_field(&base_receipt, "id", json!("c2"))?,
        "batch",
        json!(2),
    )?;
    let delivered = json!([base_receipt.clone(), child_receipt]);
    let with_child = json!([
        call.clone(),
        result.clone(),
        child_events[0].clone(),
        child_events[1].clone(),
    ]);

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": delivered.clone(), "events": with_child.clone()}),
        0,
    )?)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("evidence_only")
    );

    let child_first = json!([
        child_events[0].clone(),
        child_events[1].clone(),
        call.clone(),
        result.clone(),
    ]);
    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": delivered.clone(), "events": child_first}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let output = require_output(run_code(
        &fixture,
        &json!({
            "receipts": [
                with_field(&base_receipt, "batch", json!(2))?,
                delivered
                    .as_array()
                    .and_then(|rows| rows.get(1))
                    .ok_or("missing child receipt")?
                    .clone(),
            ],
            "events": with_child.clone(),
        }),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let output = require_output(run_code(&fixture, &json!({}), 1)?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    fixture
        .ledger
        .get_mut("rules")
        .and_then(Value::as_object_mut)
        .and_then(|rules| rules.get_mut("title"))
        .and_then(Value::as_array_mut)
        .ok_or("missing rule inventory")?
        .push(json!("c1"));
    let output = require_output(run_code(&fixture, &json!({}), 0)?)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("evidence_only")
    );

    let mismatch = execute_documents(&fixture.ledger, &fixture.capture, Some(&"0".repeat(64)))?;
    assert_eq!(mismatch.code, 2);
    assert!(mismatch.stderr.contains("digest mismatch"));

    let empty_child_result = json!([
        call.clone(),
        result.clone(),
        child_events[0].clone(),
        with_field(&child_events[1], "text", json!(""))?,
    ]);
    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": delivered.clone(), "events": empty_child_result}),
        0,
    )?)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("evidence_only")
    );

    let output = require_output(run_code(
        &fixture,
        &json!({"events": [call.clone(), with_field(&result, "text", json!(""))?]}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": [with_field(&base_receipt, "text", json!(""))?]}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    assert_eq!(
        run_code(
            &fixture,
            &json!({"events": [call.clone(), result.clone(), {"id": "unknown"}]}),
            2,
        )?,
        None
    );
    assert_eq!(
        run_code(
            &fixture,
            &json!({"receipts": [base_receipt.clone(), {"id": "unknown"}]}),
            2,
        )?,
        None
    );
    assert_eq!(run_code(&fixture, &json!({"complete": false}), 2)?, None);
    assert_eq!(
        run_code(
            &fixture,
            &json!({
                "events": [
                    call.clone(),
                    result.clone(),
                    with_field(&call, "id", json!("x"))?,
                    with_field(&call, "id", json!("x"))?,
                ],
            }),
            2,
        )?,
        None
    );

    fixture
        .ledger
        .get_mut("calls")
        .and_then(Value::as_array_mut)
        .ok_or("missing ledger calls")?
        .push(call);
    assert_eq!(run_code(&fixture, &json!({}), 2)?, None);
    Ok(())
}

/// Build a single-call fixture whose result text is supplied explicitly.
fn literal_fixture(text: &str) -> Fixture {
    let args = json!({"name": "style"});
    let digest = harness::sha256(text.as_bytes());
    let ledger = json!({
        "case": "literal",
        "model": "model",
        "provider": "fixture",
        "decision": 2,
        "rules": {"title": ["c1"]},
        "calls": [{
            "id": "c1",
            "batch": 1,
            "args": args.clone(),
            "sha256": digest,
        }],
    });
    let capture = json!({
        "case": "literal",
        "model": "model",
        "provider": "fixture",
        "decision": 2,
        "receipts": [{"id": "c1", "batch": 1, "text": text}],
        "events": [
            {"id": "c1", "kind": "call", "tool": "skill_view", "args": args},
            {"id": "c1", "kind": "result", "text": text},
        ],
    });
    Fixture { ledger, capture }
}

#[test]
fn blank_and_whitespace_results_are_literal() -> TestResult {
    for text in ["", " ", " \t\n", "\u{00a0}"] {
        let fixture = literal_fixture(text);
        let output = require_output(run_code(&fixture, &json!({}), 0)?)?;
        assert_eq!(
            output.get("decision").and_then(Value::as_str),
            Some("evidence_only"),
            "literal text {text:?} must not be treated as missing"
        );
        assert_eq!(count_of(&output, "available"), Some(1));
        assert_eq!(count_of(&output, "unknown"), Some(0));
        assert_eq!(count_of(&output, "not_exact"), Some(0));
    }
    let fixture = literal_fixture("Use sentence case.");
    let changed = with_field(
        fixture
            .capture
            .get("events")
            .and_then(Value::as_array)
            .and_then(|events| events.get(1))
            .ok_or("missing result event")?,
        "text",
        json!("Use sentence case. "),
    )?;
    let output = require_output(run_code(
        &fixture,
        &json!({"events": [
            fixture
                .capture
                .get("events")
                .and_then(Value::as_array)
                .and_then(|events| events.first())
                .ok_or("missing call event")?
                .clone(),
            changed,
        ]}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));
    Ok(())
}

#[test]
fn null_and_empty_streams_are_distinct() -> TestResult {
    let fixture = literal_fixture(TEXT);
    let base_events = fixture
        .capture
        .get("events")
        .and_then(Value::as_array)
        .ok_or("missing base events")?
        .clone();
    let base_receipt = fixture
        .capture
        .get("receipts")
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
        .ok_or("missing base receipt")?
        .clone();

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": null, "events": null}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "unknown"), Some(1));
    assert_eq!(count_of(&output, "not_exact"), Some(0));

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": [], "events": null}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "unknown"), Some(0));
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": null, "events": []}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "unknown"), Some(0));
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": null, "events": base_events}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "unknown"), Some(1));

    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": [base_receipt], "events": []}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let missing_stream = without_field(&fixture.capture, "events")?;
    let run = execute_documents(&fixture.ledger, &missing_stream, None)?;
    assert_eq!(run.code, 2);
    assert_ne!(run.stderr, "");
    Ok(())
}

#[test]
fn duplicate_json_keys_and_digest_mismatch_fail_closed() -> TestResult {
    let duplicate_ledger = r#"{"case":"demo","case":"demo","model":"m","provider":"p","decision":2,"rules":{},"calls":[]}"#;
    let capture =
        r#"{"case":"demo","model":"m","provider":"p","decision":2,"receipts":null,"events":null}"#;
    let pin = harness::sha256(duplicate_ledger.as_bytes());
    let run = execute_text(duplicate_ledger, capture, &pin)?;
    assert_eq!(run.code, 2);
    assert!(run.stderr.contains("duplicate JSON key"));

    let ledger = r#"{"case":"demo","model":"m","provider":"p","decision":2,"rules":{"title":["c1"]},"calls":[]}"#;
    let duplicate_capture = r#"{"case":"demo","model":"m","provider":"p","decision":2,"receipts":null,"events":null,"events":null}"#;
    let pin = harness::sha256(ledger.as_bytes());
    let run = execute_text(ledger, duplicate_capture, &pin)?;
    assert_eq!(run.code, 2);
    assert!(run.stderr.contains("duplicate JSON key"));

    let fixture = literal_fixture(TEXT);
    let run = execute_documents(
        &fixture.ledger,
        &fixture.capture,
        Some(&harness::sha256(b"different ledger bytes")),
    )?;
    assert_eq!(run.code, 2);
    assert!(run.stderr.contains("digest mismatch"));

    let run = execute_documents(&fixture.ledger, &fixture.capture, Some("ABC"))?;
    assert_eq!(run.code, 2);
    assert!(run.stderr.contains("digest mismatch"));
    Ok(())
}

#[test]
fn malformed_unrelated_rows_are_rejected() -> TestResult {
    let fixture = literal_fixture(TEXT);
    let base_events = fixture
        .capture
        .get("events")
        .and_then(Value::as_array)
        .ok_or("missing base events")?
        .clone();
    let base_receipt = fixture
        .capture
        .get("receipts")
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
        .ok_or("missing base receipt")?
        .clone();

    let cases = [
        json!({"receipts": [base_receipt.clone(), {"id": "x", "batch": 1, "text": "a", "extra": 1}]}),
        json!({"receipts": [base_receipt.clone(), {"id": "x", "batch": 1}]}),
        json!({"receipts": [base_receipt.clone(), {"id": "x", "batch": true, "text": "a"}]}),
        json!({"receipts": [base_receipt.clone(), {"id": "x", "batch": 1, "text": 7}]}),
        json!({"events": [
            base_events[0].clone(),
            base_events[1].clone(),
            {"id": "x", "kind": "call", "tool": "skill_view", "args": {}, "extra": 1},
        ]}),
        json!({"events": [
            base_events[0].clone(),
            base_events[1].clone(),
            {"id": "x", "kind": "result", "text": 7},
        ]}),
        json!({"events": [
            base_events[0].clone(),
            base_events[1].clone(),
            {"id": "x", "kind": "other", "text": "a"},
        ]}),
        json!({"events": [
            base_events[0].clone(),
            base_events[1].clone(),
            {"id": " ", "kind": "result", "text": "a"},
        ]}),
    ];
    for updates in cases {
        assert_eq!(run_code(&fixture, &updates, 2)?, None);
    }

    let allowed = json!([
        base_events[0].clone(),
        base_events[1].clone(),
        {"id": "x", "kind": "call", "tool": "skill_view", "args": {}},
        {"id": "x", "kind": "result", "text": "a"},
    ]);
    let output = require_output(run_code(&fixture, &json!({"events": allowed}), 0)?)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("evidence_only")
    );

    let duplicate = json!([
        base_events[0].clone(),
        base_events[1].clone(),
        {"id": "x", "kind": "call", "tool": "skill_view", "args": {}},
        {"id": "x", "kind": "call", "tool": "skill_view", "args": {}},
    ]);
    assert_eq!(run_code(&fixture, &json!({"events": duplicate}), 2)?, None);
    Ok(())
}

/// Build a root and reference fixture with configurable owner batch.
fn reference_fixture(root_batch: u64, child_batch: u64) -> Fixture {
    let args = json!({"name": "style"});
    let reference_args = json!({"name": "style", "file_path": "references/x.md"});
    let digest = harness::sha256(TEXT.as_bytes());
    let ledger = json!({
        "case": "reference",
        "model": "model",
        "provider": "fixture",
        "decision": 4,
        "rules": {"title": ["c2"]},
        "calls": [
            {
                "id": "c1",
                "batch": root_batch,
                "args": args.clone(),
                "sha256": digest.clone(),
            },
            {
                "id": "c2",
                "batch": child_batch,
                "args": reference_args.clone(),
                "sha256": digest,
                "owner": "c1",
            },
        ],
    });
    let capture = json!({
        "case": "reference",
        "model": "model",
        "provider": "fixture",
        "decision": 4,
        "receipts": [
            {"id": "c1", "batch": root_batch, "text": TEXT},
            {"id": "c2", "batch": child_batch, "text": TEXT},
        ],
        "events": [
            {"id": "c1", "kind": "call", "tool": "skill_view", "args": args},
            {"id": "c1", "kind": "result", "text": TEXT},
            {"id": "c2", "kind": "call", "tool": "skill_view", "args": reference_args},
            {"id": "c2", "kind": "result", "text": TEXT},
        ],
    });
    Fixture { ledger, capture }
}

#[test]
fn owner_and_reference_ordering_is_enforced() -> TestResult {
    let fixture = reference_fixture(1, 2);
    let events = fixture
        .capture
        .get("events")
        .and_then(Value::as_array)
        .ok_or("missing reference events")?
        .clone();
    let receipts = fixture
        .capture
        .get("receipts")
        .and_then(Value::as_array)
        .ok_or("missing reference receipts")?
        .clone();

    let output = require_output(run_code(&fixture, &json!({}), 0)?)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("evidence_only")
    );

    let child_first = json!([
        events[2].clone(),
        events[3].clone(),
        events[0].clone(),
        events[1].clone(),
    ]);
    let output = require_output(run_code(&fixture, &json!({"events": child_first}), 1)?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let interleaved = json!([
        events[0].clone(),
        events[2].clone(),
        events[3].clone(),
        events[1].clone(),
    ]);
    let output = require_output(run_code(&fixture, &json!({"events": interleaved}), 1)?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let late_root_receipt = json!([
        with_field(&receipts[0], "batch", json!(2))?,
        receipts[1].clone(),
    ]);
    let output = require_output(run_code(
        &fixture,
        &json!({"receipts": late_root_receipt}),
        1,
    )?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let late_root_event = json!([
        events[0].clone(),
        events[2].clone(),
        events[3].clone(),
        with_field(&events[1], "text", json!("Use"))?,
    ]);
    let output = require_output(run_code(&fixture, &json!({"events": late_root_event}), 1)?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let equal_batch = reference_fixture(2, 2);
    let output = require_output(run_code(&equal_batch, &json!({}), 1)?)?;
    assert_eq!(count_of(&output, "not_exact"), Some(1));

    let mut reversed = reference_fixture(1, 2);
    reversed
        .ledger
        .get_mut("calls")
        .and_then(Value::as_array_mut)
        .ok_or("missing reference calls")?
        .reverse();
    assert_eq!(run_code(&reversed, &json!({}), 2)?, None);

    let mut wrong_owner = reference_fixture(1, 2);
    wrong_owner.ledger["calls"][0]["args"] = json!({"name": "other"});
    assert_eq!(run_code(&wrong_owner, &json!({}), 2)?, None);

    let mut missing_owner = reference_fixture(1, 2);
    missing_owner.ledger["calls"][1]
        .as_object_mut()
        .ok_or("missing child call")?
        .remove("owner");
    assert_eq!(run_code(&missing_owner, &json!({}), 2)?, None);

    let mut extra_reference = reference_fixture(1, 2);
    extra_reference.ledger["calls"][1]["args"]["extra"] = json!("x");
    assert_eq!(run_code(&extra_reference, &json!({}), 2)?, None);

    let mut root_owner = reference_fixture(1, 2);
    root_owner.ledger["calls"][0]["owner"] = json!("c2");
    assert_eq!(run_code(&root_owner, &json!({}), 2)?, None);
    Ok(())
}

#[test]
fn count_and_label_types_are_strict() -> TestResult {
    let fixture = literal_fixture(TEXT);

    let mut zero_batch = fixture.ledger.clone();
    zero_batch["calls"][0]["batch"] = json!(0);
    assert_eq!(
        execute_documents(&zero_batch, &fixture.capture, None)?.code,
        2
    );

    let mut boolean_batch = fixture.ledger.clone();
    boolean_batch["calls"][0]["batch"] = json!(true);
    assert_eq!(
        execute_documents(&boolean_batch, &fixture.capture, None)?.code,
        2
    );

    let mut zero_decision = fixture.ledger.clone();
    zero_decision["decision"] = json!(0);
    assert_eq!(
        execute_documents(&zero_decision, &fixture.capture, None)?.code,
        2
    );

    let mut blank_case = fixture.ledger.clone();
    blank_case["case"] = json!(" \t");
    assert_eq!(
        execute_documents(&blank_case, &fixture.capture, None)?.code,
        2
    );

    let mut uppercase_digest = fixture.ledger.clone();
    uppercase_digest["calls"][0]["sha256"] = json!("A".repeat(64));
    assert_eq!(
        execute_documents(&uppercase_digest, &fixture.capture, None)?.code,
        2
    );

    let mut numeric_result = fixture.capture.clone();
    numeric_result["events"][1]["text"] = json!(7);
    assert_eq!(
        execute_documents(&fixture.ledger, &numeric_result, None)?.code,
        2
    );

    let mut numeric_receipt = fixture.capture.clone();
    numeric_receipt["receipts"][0]["text"] = json!(7);
    assert_eq!(
        execute_documents(&fixture.ledger, &numeric_receipt, None)?.code,
        2
    );

    let mut extra_root_arg = fixture.ledger.clone();
    extra_root_arg["calls"][0]["args"]["extra"] = json!("x");
    assert_eq!(
        execute_documents(&extra_root_arg, &fixture.capture, None)?.code,
        2
    );
    Ok(())
}
