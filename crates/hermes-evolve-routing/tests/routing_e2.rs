//! Ported regression tests for the routing order surface split and N=1 smoke.
//!
//! Mirrors upstream `tests/routing/test_surface.py` and
//! `tests/routing/test_smoke.py` with deterministic offline fixtures.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::unreadable_literal
)]

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_lm::nous::verify_meter;
use hermes_evolve_routing::catalog::{SkillCatalog, SkillEntry};
use hermes_evolve_routing::dataset::{RoutingDataset, RoutingExample};
use hermes_evolve_routing::order::{plan as order_plan, replay, replay_with_roster};
use hermes_evolve_routing::smoke::{
    CATALOG_PIN, DATASET_PIN, Pins, SmokeConfig, SmokeResponse, SmokeTransport, paths,
    run_with_key, verify,
};
use hermes_evolve_routing::surface::{SCHEMA, load_roster};
use serde_json::{Map, Value, json};

const MODEL: &str = hermes_evolve_lm::nous::MODELS[0];

type ValueMut = (&'static str, Box<dyn Fn(&mut Value)>);
type ConfigMut = (&'static str, Box<dyn Fn(&mut SmokeConfig)>);
type FixtureCase = (&'static str, Box<dyn Fn(&mut Fixture)>, bool);
type Edit = (usize, Box<dyn Fn(&Value) -> Value>);

fn catalog() -> SkillCatalog {
    SkillCatalog::new(vec![
        SkillEntry::new("shown", "a"),
        SkillEntry::new("cli-hidden", "b"),
        SkillEntry::new("env-hidden", "c"),
        SkillEntry::new("mac-only", "d"),
        SkillEntry::new("missing", "e"),
        SkillEntry::new("dup", "f"),
    ])
    .unwrap()
}

fn dataset() -> RoutingDataset {
    RoutingDataset::new(vec![
        RoutingExample::new("p1", "q1", Some("shown")),
        RoutingExample::new("p2", "q2", Some("cli-hidden")),
        RoutingExample::new("p3", "q3", Some("env-hidden")),
        RoutingExample::new("p4", "q4", Some("mac-only")),
        RoutingExample::new("p5", "q5", Some("missing")),
        RoutingExample::new("p6", "q6", Some("dup")),
        RoutingExample::new("n1", "q7", None)
            .with_kind("hard_negative")
            .with_decoy("mac-only"),
        RoutingExample::new("n2", "q8", None).with_kind("no_skill"),
    ])
}

fn roster_json(cat: &SkillCatalog) -> Value {
    json!({
        "schema": SCHEMA,
        "hermes_pin": "a".repeat(40),
        "platform": "linux",
        "session": "cli",
        "catalog_digest": cat.digest(),
        "skills": {
            "shown": {"indexed": true, "listed": true, "load": "success"},
            "cli-hidden": {"indexed": false, "listed": true, "load": "success"},
            "env-hidden": {"indexed": false, "listed": false, "load": "success"},
            "mac-only": {"indexed": false, "listed": false, "load": "unsupported_platform"},
            "dup": {"indexed": true, "listed": true, "load": "ambiguous"}
        }
    })
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_string(value).unwrap()).unwrap();
}

fn rows(cat: &SkillCatalog, ds: &RoutingDataset) -> Vec<Value> {
    order_plan(ds, cat)
        .unwrap()
        .into_iter()
        .map(|(example, arm, pool)| {
            json!({
                "id": example.id,
                "arm": arm,
                "output": example.expected.unwrap_or_else(|| "NONE".to_owned()),
                "catalog": pool.digest(),
                "dataset": ds.digest(),
            })
        })
        .collect()
}

#[test]
fn loaded_roster_cannot_be_reused_after_catalog_edit() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("roster.json");
    let cat = catalog();
    let ds = dataset();
    write_json(&path, &roster_json(&cat));
    let loaded = load_roster(&path, &cat).unwrap();
    let edited = cat
        .with_descriptions([("shown", "edited description")])
        .unwrap();
    let trace = rows(&edited, &ds);
    let error = replay_with_roster(&ds, &edited, &trace, &loaded).unwrap_err();
    assert!(error.to_string().contains("replayed catalog"), "{error}");
}

#[test]
fn surface_split_keeps_scores_and_never_counts_unknown_as_supported() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("r.json");
    let cat = catalog();
    let ds = dataset();
    write_json(&path, &roster_json(&cat));
    let mut trace = rows(&cat, &ds);
    for row in &mut trace {
        if row["id"] == "p1" && row["arm"] == "original0" {
            row["output"] = json!("mac-only");
        }
    }
    let plain = replay(&ds, &cat, &trace).unwrap();
    assert!(plain.surface.is_none());
    let loaded = load_roster(&path, &cat).unwrap();
    let mut diag = replay_with_roster(&ds, &cat, &trace, &loaded).unwrap();
    let surface = diag.surface.take().unwrap();
    let mut diag_map = diag.as_dict();
    diag_map.as_object_mut().expect("object").remove("surface");
    assert_eq!(diag_map, plain.as_dict());
    assert_eq!(surface.requests, 8);
    assert_eq!(surface.counts.values().sum::<usize>(), 8);
    assert_eq!(surface.counts["eligible"], 1);
    assert_eq!(surface.counts["not_indexed"], 1);
    assert_eq!(surface.counts["unlisted"], 1);
    assert_eq!(surface.counts["refused"], 2);
    assert_eq!(surface.counts["unknown"], 1);
    assert_eq!(surface.counts["abstain"], 2);
    assert_eq!(surface.supported_requests, 3);
    assert_eq!(surface.correct_by_status["eligible"]["original0"], 0);
    assert_eq!(surface.correct_by_status["eligible"]["reverse0"], 1);
    assert_eq!(
        surface.not_supported,
        [
            ("p2".to_owned(), "not_indexed".to_owned()),
            ("p3".to_owned(), "unlisted".to_owned()),
            ("p4".to_owned(), "refused".to_owned()),
            ("p5".to_owned(), "unknown".to_owned()),
            ("p6".to_owned(), "refused".to_owned()),
        ]
        .into_iter()
        .collect()
    );
    assert_eq!(surface.refused_loads["unsupported_platform"], 1);
    assert_eq!(surface.refused_loads["ambiguous"], 1);
    assert_eq!(surface.catalog_names_missing, vec!["missing".to_owned()]);
    for arm in plain.correct.keys() {
        assert_eq!(surface.correct_by_status["refused"][arm], 2);
    }
}

#[test]
fn roster_provenance_is_required() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("r.json");
    let cat = catalog();
    let base = roster_json(&cat);
    let mutations: Vec<ValueMut> = vec![
        (
            "catalog_digest",
            Box::new(|value| value["catalog_digest"] = json!("0".repeat(16))),
        ),
        (
            "catalog_digest_null",
            Box::new(|value| value["catalog_digest"] = Value::Null),
        ),
        (
            "hermes_pin",
            Box::new(|value| value["hermes_pin"] = json!("abc")),
        ),
        ("session", Box::new(|value| value["session"] = json!(""))),
        (
            "platform",
            Box::new(|value| value["platform"] = Value::Null),
        ),
        ("schema", Box::new(|value| value["schema"] = json!("v0"))),
        ("extra", Box::new(|value| value["extra"] = json!(1))),
        (
            "entry_fields",
            Box::new(|value| value["skills"]["shown"] = json!({"indexed": true, "listed": true})),
        ),
        (
            "entry_types",
            Box::new(|value| {
                value["skills"]["shown"] =
                    json!({"indexed": "yes", "listed": true, "load": "success"});
            }),
        ),
        (
            "empty_skills",
            Box::new(|value| value["skills"] = json!({})),
        ),
    ];
    for (name, mutate) in mutations {
        let mut value = base.clone();
        mutate(&mut value);
        write_json(&path, &value);
        assert!(load_roster(&path, &cat).is_err(), "{name}");
    }
}

#[test]
fn roster_rejects_duplicate_keys_and_missing_digest() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("r.json");
    let cat = catalog();
    let text = serde_json::to_string(&roster_json(&cat)).unwrap();
    let duplicated = format!("{}, \"schema\": \"{}\"}}", &text[..text.len() - 1], SCHEMA);
    fs::write(&path, duplicated).unwrap();
    let error = load_roster(&path, &cat).unwrap_err();
    assert!(error.to_string().contains("duplicate"), "{error}");
    let mut missing = roster_json(&cat);
    missing.as_object_mut().unwrap().remove("catalog_digest");
    write_json(&path, &missing);
    assert!(load_roster(&path, &cat).is_err());
}

#[test]
fn evidence_readers_reject_oversized_files() {
    let temp = tempfile::tempdir().unwrap();
    let cat = catalog();
    let roster = temp.path().join("roster.json");
    let file = fs::File::create(&roster).unwrap();
    file.set_len(8 * 1024 * 1024 + 1).unwrap();
    let error = load_roster(&roster, &cat).unwrap_err();
    assert!(error.to_string().contains("exceeds"), "{error}");

    let (skills, pins) = skills_dir(temp.path());
    let dataset = smoke_dataset();
    let out = temp.path().join("smoke.json");
    let plan = paths(&out).1;
    let file = fs::File::create(&plan).unwrap();
    file.set_len(8 * 1024 * 1024 + 1).unwrap();
    let error = verify(&skills, &out, &dataset, &pins).unwrap_err();
    assert!(error.to_string().contains("exceeds"), "{error}");
}

struct Fixture {
    sent: RefCell<Vec<String>>,
    status: u16,
    model: String,
    usage: bool,
    finish: String,
    text: String,
}

impl Fixture {
    fn new(model: &str) -> Self {
        Self {
            sent: RefCell::new(Vec::new()),
            status: 200,
            model: model.to_owned(),
            usage: true,
            finish: "stop".to_owned(),
            text: "apple-notes".to_owned(),
        }
    }

    fn sent(&self) -> Vec<String> {
        self.sent.borrow().clone()
    }
}

impl SmokeTransport for Fixture {
    fn send(&self, body: &str) -> hermes_evolve_routing::Result<SmokeResponse> {
        self.sent.borrow_mut().push(body.to_owned());
        let mut event = Map::new();
        event.insert("model".to_owned(), Value::String(self.model.clone()));
        event.insert(
            "choices".to_owned(),
            json!([{"index": 0, "delta": {"content": self.text}, "finish_reason": self.finish}]),
        );
        if self.usage {
            event.insert(
                "usage".to_owned(),
                json!({"prompt_tokens": 300, "completion_tokens": 3, "cost": 0.002}),
            );
        }
        let body = format!("data: {}\ndata: [DONE]\n", Value::Object(event));
        Ok(SmokeResponse {
            status: self.status,
            body,
        })
    }
}

struct RawTransport {
    body: String,
}

impl SmokeTransport for RawTransport {
    fn send(&self, _body: &str) -> hermes_evolve_routing::Result<SmokeResponse> {
        Ok(SmokeResponse {
            status: 200,
            body: self.body.clone(),
        })
    }
}

fn skills_dir(root: &Path) -> (PathBuf, Pins) {
    let skills = root.join("skills");
    for name in ["apple-notes", "maps"] {
        let directory = skills.join(name);
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: {name} things\n---\nbody\n"),
        )
        .unwrap();
    }
    let catalog = SkillCatalog::from_skills_dir(&skills).unwrap();
    let dataset = RoutingDataset::new(vec![RoutingExample::new(
        "pos-apple-notes-test",
        "open my apple notes",
        Some("apple-notes"),
    )]);
    let pins = Pins {
        catalog: catalog.digest(),
        dataset: dataset.digest(),
    };
    (skills, pins)
}

fn smoke_dataset() -> RoutingDataset {
    RoutingDataset::new(vec![RoutingExample::new(
        "pos-apple-notes-test",
        "open my apple notes",
        Some("apple-notes"),
    )])
}

fn config(out: &Path, pins: &Pins) -> SmokeConfig {
    let mut config = SmokeConfig::new(MODEL, 64, "pos-apple-notes-test", out.to_path_buf());
    config.pins = pins.clone();
    config
}

#[test]
fn smoke_sends_one_planned_request_and_binds_its_receipt() {
    let temp = tempfile::tempdir().unwrap();
    let (skills, pins) = skills_dir(temp.path());
    let dataset = smoke_dataset();
    let fixture = Fixture::new(MODEL);
    let out = temp.path().join("smoke.json");
    let row = run_with_key(
        &config(&out, &pins),
        &skills,
        &dataset,
        &fixture,
        Some("offline-fixture"),
    )
    .unwrap();
    let (plan_path, receipts_path) = (paths(&out).1, paths(&out).2);
    let plan: Value = serde_json::from_str(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    let receipt_text = fs::read_to_string(&receipts_path).unwrap();
    let receipt: Value = serde_json::from_str(receipt_text.trim()).unwrap();
    let saved: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    let sent = fixture.sent();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        hermes_evolve_routing::order::prompt_digest(&sent[0]),
        plan["expected_request_sha256"]
    );
    assert_eq!(receipt["request_sha256"], row["request_sha256"]);
    assert_eq!(row["request_sha256"], plan["expected_request_sha256"]);
    let body: Value = serde_json::from_str(&sent[0]).unwrap();
    assert_eq!(body["model"], json!(MODEL));
    assert_eq!(body["max_tokens"], json!(64));
    assert!(
        body["messages"][0]["content"]
            .as_str()
            .unwrap()
            .ends_with("Skill:")
    );
    assert_eq!(saved["decision"], json!("apple-notes"));
    assert!(verify(&skills, &out, &dataset, &pins).is_ok());
}

#[test]
fn smoke_refuses_incomplete_or_unsupported_routes_before_files() {
    let temp = tempfile::tempdir().unwrap();
    let (skills, pins) = skills_dir(temp.path());
    let dataset = smoke_dataset();
    let mutations: Vec<ConfigMut> = vec![
        ("role_none", Box::new(|c| c.role = String::new())),
        ("role_judge", Box::new(|c| c.role = "judge".to_owned())),
        ("provider_none", Box::new(|c| c.provider = String::new())),
        (
            "provider_ollama",
            Box::new(|c| c.provider = "ollama".to_owned()),
        ),
        ("model_none", Box::new(|c| c.model = String::new())),
        (
            "model_unlisted",
            Box::new(|c| c.model = "alt-model:35b".to_owned()),
        ),
        ("max_tokens_zero", Box::new(|c| c.max_tokens = 0)),
        ("max_tokens_large", Box::new(|c| c.max_tokens = 5000)),
        ("max_requests_two", Box::new(|c| c.max_requests = 2)),
        ("max_requests_many", Box::new(|c| c.max_requests = 120)),
        (
            "request_unknown",
            Box::new(|c| c.request_id = "pos-apple-notes-dev".to_owned()),
        ),
    ];
    for (name, mutate) in mutations {
        let fixture = Fixture::new(MODEL);
        let out = temp.path().join("out").join("s.json");
        let mut config = config(&out, &pins);
        mutate(&mut config);
        let result = run_with_key(
            &config,
            &skills,
            &dataset,
            &fixture,
            Some("offline-fixture"),
        );
        assert!(result.is_err(), "{name}");
        assert!(fixture.sent().is_empty(), "{name}");
        assert!(!temp.path().join("out").exists(), "{name}");
    }
}

#[test]
fn smoke_refuses_missing_key_unpinned_catalog_and_reused_output() {
    let temp = tempfile::tempdir().unwrap();
    let (skills, pins) = skills_dir(temp.path());
    let dataset = smoke_dataset();
    let fixture = Fixture::new(MODEL);
    let out = temp.path().join("s.json");
    let missing = temp.path().join("missing").join("out.json");
    assert!(run_with_key(&config(&missing, &pins), &skills, &dataset, &fixture, None).is_err());
    assert_eq!(fixture.sent(), [] as [String; 0]);
    let mut unpinned = pins.clone();
    unpinned.catalog = "0".repeat(16);
    assert!(
        run_with_key(
            &config(&out, &unpinned),
            &skills,
            &dataset,
            &fixture,
            Some("offline-fixture")
        )
        .is_err()
    );
    assert_eq!(fixture.sent(), [] as [String; 0]);
    assert!(temp.path().read_dir().unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("s.")
    }));
}

#[test]
fn smoke_fails_closed_without_retry() {
    let cases: Vec<FixtureCase> = vec![
        ("status_503", Box::new(|f| f.status = 503), false),
        ("status_401", Box::new(|f| f.status = 401), false),
        (
            "wrong_model",
            Box::new(|f| f.model = "other/model".to_owned()),
            true,
        ),
        ("no_usage", Box::new(|f| f.usage = false), false),
        (
            "finish_length",
            Box::new(|f| f.finish = "length".to_owned()),
            true,
        ),
        ("empty_text", Box::new(|f| f.text = String::new()), true),
    ];
    for (name, mutate, receipt_expected) in cases {
        let temp = tempfile::tempdir().unwrap();
        let (skills, pins) = skills_dir(temp.path());
        let dataset = smoke_dataset();
        let mut fixture = Fixture::new(MODEL);
        mutate(&mut fixture);
        let out = temp.path().join("s.json");
        let result = run_with_key(
            &config(&out, &pins),
            &skills,
            &dataset,
            &fixture,
            Some("offline-fixture"),
        );
        assert!(result.is_err(), "{name}");
        assert_eq!(fixture.sent().len(), 1, "{name}");
        assert!(!out.exists(), "{name}");
        let saved = fs::read_to_string(paths(&out).2).unwrap_or_default();
        assert_eq!(!saved.is_empty(), receipt_expected, "{name}");
    }
}

#[test]
fn smoke_persists_usage_when_a_later_event_fails() {
    let temp = tempfile::tempdir().unwrap();
    let (skills, pins) = skills_dir(temp.path());
    let dataset = smoke_dataset();
    let body = format!(
        "data: {}\ndata: {}\ndata: [DONE]\n",
        json!({"usage": {"prompt_tokens": 300, "completion_tokens": 3, "cost": 0.002}}),
        json!({"choices": [{"index": 1}]})
    );
    let transport = RawTransport { body };
    let out = temp.path().join("s.json");
    let error = run_with_key(
        &config(&out, &pins),
        &skills,
        &dataset,
        &transport,
        Some("offline-fixture"),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("expected one completion"),
        "{error}"
    );
    assert!(!out.exists());
    let saved = fs::read_to_string(paths(&out).2).unwrap();
    let receipt: Value = serde_json::from_str(saved.trim()).unwrap();
    assert_eq!(receipt["stream_failed"], json!(true));
    assert_eq!(receipt["cost"], json!(0.002));
    assert_eq!(receipt["prompt"], json!(300));
    assert_eq!(receipt["output"], json!(3));
    assert!(receipt.get("output_sha256").is_none());
    assert!(verify_meter(&[json!({"calls": 1})], &[receipt]).is_err());
    assert!(verify(&skills, &out, &dataset, &pins).is_err());
}

#[test]
fn smoke_marks_conflicting_costs_and_refuses_verification() {
    let temp = tempfile::tempdir().unwrap();
    let (skills, pins) = skills_dir(temp.path());
    let dataset = smoke_dataset();
    let body = format!(
        "data: {}\ndata: {}\ndata: [DONE]\n",
        json!({
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"content": "apple-notes"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 3, "cost": 0.002}
        }),
        json!({"usage": {"prompt_tokens": 301, "completion_tokens": 4, "cost": 0.003}})
    );
    let transport = RawTransport { body };
    let out = temp.path().join("s.json");
    let error = run_with_key(
        &config(&out, &pins),
        &skills,
        &dataset,
        &transport,
        Some("offline-fixture"),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("conflicting Nous charges"),
        "{error}"
    );
    let saved = fs::read_to_string(paths(&out).2).unwrap();
    let receipt: Value = serde_json::from_str(saved.trim()).unwrap();
    assert_eq!(receipt["stream_failed"], json!(true));
    assert_eq!(receipt["cost"], Value::Null);
    assert_eq!(receipt["reported_costs"], json!([0.002, 0.003]));
    assert!(receipt.get("output_sha256").is_none());
    assert!(verify_meter(&[json!({"calls": 1})], std::slice::from_ref(&receipt)).is_err());
    let mut ambiguous = receipt;
    ambiguous.as_object_mut().unwrap().remove("stream_failed");
    let error = verify_meter(&[json!({"calls": 1})], &[ambiguous]).unwrap_err();
    assert!(
        error.to_string().contains("ambiguous reported cost"),
        "{error}"
    );
    assert!(verify(&skills, &out, &dataset, &pins).is_err());
}

#[test]
fn verify_rejects_tampered_or_unbound_evidence() {
    let temp = tempfile::tempdir().unwrap();
    let (skills, pins) = skills_dir(temp.path());
    let dataset = smoke_dataset();
    let fixture = Fixture::new(MODEL);
    let out = temp.path().join("s.json");
    run_with_key(
        &config(&out, &pins),
        &skills,
        &dataset,
        &fixture,
        Some("offline-fixture"),
    )
    .unwrap();
    let (_, plan_path, receipt_path) = paths(&out);
    let saved = [
        fs::read_to_string(&out).unwrap(),
        fs::read_to_string(&plan_path).unwrap(),
        fs::read_to_string(&receipt_path).unwrap(),
    ];
    let change = |key: &'static str, value: Value| {
        Box::new(move |value_in: &Value| {
            let mut object = value_in.as_object().unwrap().clone();
            object.insert(key.to_owned(), value.clone());
            Value::Object(object)
        }) as Box<dyn Fn(&Value) -> Value>
    };
    let edits: Vec<Edit> = vec![
        (0, change("seconds", json!(-1))),
        (0, change("output_tokens", json!(3.0))),
        (0, change("finish", json!("length"))),
        (0, change("decision", json!("unrelated"))),
        (0, change("output", json!(""))),
        (0, change("request_id", json!("pos-maps-test"))),
        (0, change("prompt_sha256", json!("b".repeat(64)))),
        (1, change("provider", json!("other"))),
        (1, change("catalog", json!("unrelated"))),
        (1, change("dataset", json!("unrelated"))),
        (1, change("max_requests", json!(true))),
        (1, change("max_tokens", json!(65))),
        (2, change("cost", json!(0.001))),
        (2, change("models", json!(["other/model"]))),
        (2, change("request_sha256", json!("a".repeat(64)))),
    ];
    let target = |index: usize| match index {
        0 => out.clone(),
        1 => plan_path.clone(),
        _ => receipt_path.clone(),
    };
    for (index, edit) in edits {
        let path = target(index);
        let parsed: Value = serde_json::from_str(saved[index].trim()).unwrap();
        fs::write(&path, serde_json::to_string(&edit(&parsed)).unwrap()).unwrap();
        assert!(verify(&skills, &out, &dataset, &pins).is_err(), "{index}");
        fs::write(&path, &saved[index]).unwrap();
    }
    let parsed: Value = serde_json::from_str(saved[2].trim()).unwrap();
    fs::write(&receipt_path, "").unwrap();
    assert!(verify(&skills, &out, &dataset, &pins).is_err());
    let duplicated = format!(
        "{}\n{}\n",
        serde_json::to_string(&parsed).unwrap(),
        serde_json::to_string(&parsed).unwrap()
    );
    fs::write(&receipt_path, duplicated).unwrap();
    assert!(verify(&skills, &out, &dataset, &pins).is_err());
    fs::write(&receipt_path, &saved[2]).unwrap();
    assert!(verify(&skills, &out, &dataset, &pins).is_ok());
}

#[test]
fn pinned_constants_are_full_digests() {
    assert_eq!(CATALOG_PIN, "96adc9a5f48fd92d");
    assert_eq!(
        DATASET_PIN,
        "cfa1b3841ac4bf9a42e8fe3c3ebc9653c8e49ebc0584bd571d7884192281bd02"
    );
}
