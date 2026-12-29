//! Command contracts for source-row evidence exposure.

#![allow(clippy::too_many_lines, clippy::unwrap_used, clippy::expect_used)]

use std::cell::RefCell;
use std::collections::BTreeMap;

use hermes_evolve_verification::cli::{CliOutcome, CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness;
use hermes_evolve_verification::json::parse_unique;
use serde_json::{Value, json};

const OLD: &str = "The café table is booked for 6 people.";
const NEW: &str = "Change of plan: make that 9 people, please.";
const PHRASE: &str = "make that 9 people";

struct MemoryTransport {
    files: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl MemoryTransport {
    fn new(entries: &[(&str, &[u8])]) -> Self {
        let files = entries
            .iter()
            .map(|(path, bytes)| ((*path).to_owned(), bytes.to_vec()))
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

fn arguments(pin: &str) -> Vec<String> {
    [
        "evidence-exposure",
        "plan.json",
        "receipts.json",
        "--sha256",
        pin,
    ]
    .iter()
    .map(|item| (*item).to_owned())
    .collect()
}

fn row(number: i64, text: &str) -> Value {
    json!({"id": number, "role": "user", "content": text})
}

fn found(rows: &[Value]) -> Value {
    json!({
        "success": true,
        "mode": "discover",
        "query": "booking size",
        "results": [{
            "session_id": "s1",
            "title": "Dinner",
            "match_message_id": 1,
            "snippet": OLD,
            "messages": rows,
        }]
    })
}

fn scroll(rows: &[Value]) -> Value {
    json!({
        "success": true,
        "mode": "scroll",
        "session_id": "s1",
        "messages": rows,
    })
}

#[allow(clippy::needless_pass_by_value)]
fn call(reply: Value) -> Value {
    json!({
        "args": {"query": "booking size"},
        "reply": serde_json::to_string(&reply).unwrap(),
    })
}

#[allow(clippy::needless_pass_by_value)]
fn follow(reply: Value) -> Value {
    json!({
        "args": {"session_id": "s1", "around_message_id": 1},
        "reply": serde_json::to_string(&reply).unwrap(),
    })
}

fn plan() -> Value {
    json!({
        "stores": {"a": {
            "m1": {"session": "s1", "text": OLD},
            "m2": {"session": "s1", "text": NEW},
            "m3": {"session": "s2", "text": NEW},
        }},
        "cases": [{
            "id": "c1",
            "group": "g1",
            "store": "a",
            "question": "How many seats?",
            "required": [[{"source": "m2", "text": PHRASE}]],
            "stale": [{"source": "m1", "text": "booked for 6"}],
        }]
    })
}

#[allow(clippy::needless_pass_by_value)]
fn arm(calls: Vec<Value>) -> Value {
    json!({
        "rows": {"a": {"m1": 1, "m2": 2, "m3": 3}},
        "calls": {"c1": calls},
    })
}

fn receipts() -> Value {
    let first = call(found(&[row(1, OLD)]));
    json!({
        "control": arm(vec![first.clone()]),
        "candidate": arm(vec![
            first,
            follow(scroll(&[row(1, OLD), row(2, NEW)])),
        ]),
    })
}

fn run_raw(plan: &[u8], receipts: &[u8], pin: &str) -> CliOutcome {
    let transport = MemoryTransport::new(&[("plan.json", plan), ("receipts.json", receipts)]);
    run_with_transport(&arguments(pin), &transport)
}

fn run_documents(plan: &Value, receipts: &Value, pin: Option<&str>) -> CliOutcome {
    let plan = serde_json::to_vec(plan).unwrap();
    let receipts = serde_json::to_vec(receipts).unwrap();
    let computed;
    let pin = if let Some(pin) = pin {
        pin
    } else {
        computed = harness::sha256(&plan);
        &computed
    };
    run_raw(&plan, &receipts, pin)
}

#[test]
fn first_exposure_and_scroll_are_scored_separately() {
    let plan = plan();
    let receipts = receipts();
    let accepted = run_documents(&plan, &receipts, None);
    assert_eq!(accepted.exit_code, 0, "{}", accepted.stderr);
    assert_eq!(accepted.stderr, "");
    let report = parse_unique(&accepted.stdout).unwrap();
    assert_eq!(
        report["paired"],
        json!({
            "first": {"gained": [], "lost": []},
            "final": {"gained": ["c1"], "lost": []},
        })
    );
    assert_eq!(report["identical_first_replies"], json!(1));
    assert_eq!(report["n"], json!(1));
    assert_eq!(report["groups"], json!(1));
    assert_eq!(report["candidate"]["cases"]["c1"]["first"], json!("stale"));
    assert_eq!(
        report["candidate"]["cases"]["c1"]["completed_by"],
        json!("scroll")
    );
    assert_eq!(report["candidate"]["scroll_completed"], json!(1));
    assert_eq!(report["candidate"]["final_groups_right"], json!(1));
    for private in ["people", "booked", OLD, NEW, PHRASE] {
        assert!(!accepted.stdout.contains(private));
    }

    let reversed = json!({
        "control": receipts["candidate"].clone(),
        "candidate": receipts["control"].clone(),
    });
    let held = run_documents(&plan, &reversed, None);
    assert_eq!(held.exit_code, 1, "{}", held.stderr);
    assert_eq!(held.stderr, "");
    let report = parse_unique(&held.stdout).unwrap();
    assert_eq!(report["decision"], json!("hold"));
    assert_eq!(report["paired"]["final"]["lost"], json!(["c1"]));
}

#[test]
fn cli_refuses_changed_plans_duplicate_keys_and_unusable_input() {
    let plan_bytes = serde_json::to_vec(&plan()).unwrap();
    let receipts_bytes = serde_json::to_vec(&receipts()).unwrap();
    let mismatch = run_raw(&plan_bytes, &receipts_bytes, &"0".repeat(64));
    assert_eq!(mismatch.exit_code, 2);
    assert_eq!(mismatch.stdout, "");
    assert!(mismatch.stderr.contains("evidence plan digest mismatch"));

    let malformed = run_raw(b"not JSON", &receipts_bytes, &"0".repeat(64));
    assert_eq!(malformed.exit_code, 2);
    assert!(malformed.stderr.contains("evidence plan digest mismatch"));
    let malformed_pin = harness::sha256(b"not JSON");
    let malformed = run_raw(b"not JSON", &receipts_bytes, &malformed_pin);
    assert_eq!(malformed.exit_code, 2);
    assert!(malformed.stderr.contains("invalid JSON"));

    let valid = plan();
    let duplicate_plan = br#"{
        "stores": {"a": {"m": {"session": "s", "text": "opaque"}}},
        "cases": [],
        "cases": []
    }"#;
    let duplicate_plan_pin = harness::sha256(duplicate_plan);
    let duplicate = run_raw(duplicate_plan, &receipts_bytes, &duplicate_plan_pin);
    assert_eq!(duplicate.exit_code, 2);
    assert_eq!(duplicate.stdout, "");
    assert!(duplicate.stderr.contains("duplicate JSON key"));

    let duplicate_receipts = br#"{
        "control": {"rows": {}, "calls": {}},
        "candidate": {"rows": {}, "calls": {}},
        "candidate": {"rows": {}, "calls": {}}
    }"#;
    let valid_pin = harness::sha256(&plan_bytes);
    let duplicate = run_raw(&plan_bytes, duplicate_receipts, &valid_pin);
    assert_eq!(duplicate.exit_code, 2);
    assert_eq!(duplicate.stdout, "");
    assert!(duplicate.stderr.contains("duplicate JSON key"));

    let nested_duplicate = br#"{
        "control": {"rows": {}, "calls": {}},
        "candidate": {"rows": {"a": {"m2": 2, "m2": 2}}, "calls": {}}
    }"#;
    let duplicate = run_raw(&plan_bytes, nested_duplicate, &valid_pin);
    assert_eq!(duplicate.exit_code, 2);
    assert!(duplicate.stderr.contains("duplicate JSON key"));

    let mut invalid = valid;
    invalid["cases"][0]["question"] = json!(PHRASE);
    let leaked = run_documents(&invalid, &receipts(), None);
    assert_eq!(leaked.exit_code, 2);
    assert_eq!(leaked.stdout, "");
    assert!(leaked.stderr.contains("question or call"));
    assert!(!leaked.stderr.contains(PHRASE));
}
