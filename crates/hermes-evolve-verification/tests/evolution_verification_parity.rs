//! Regression contracts for the verification crate's parity-sync additions.

#![allow(
    clippy::all,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::pedantic,
    clippy::unwrap_used
)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use hermes_evolve_instruments::error::InstrumentsError;
use hermes_evolve_instruments::relay::{PlanRoute, Planner};
use hermes_evolve_verification::answer;
use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness;
use hermes_evolve_verification::json::{parse_decimal, parse_unique};
use hermes_evolve_verification::patch_union;
use hermes_evolve_verification::placement;
use hermes_evolve_verification::relay;
use hermes_evolve_verification::repair_checkpoint;
use hermes_evolve_verification::repair_curve;
use hermes_evolve_verification::repair_edits;
use hermes_evolve_verification::repair_transitions;
use hermes_evolve_verification::scope_evidence;
use hermes_evolve_verification::witness_selection;
use hermes_evolve_verification::workload_mix;
use serde_json::{Map, Value, json};
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn digest(byte: char) -> String {
    harness::sha256(format!("fixture-{byte}").as_bytes())
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn name_set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn write_file(root: &Path, name: &str, text: &str) -> TestResult {
    let path = root.join(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, text)?;
    Ok(())
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn required<T>(value: Option<T>) -> Result<T, Box<dyn std::error::Error>> {
    value.ok_or_else(|| Box::<dyn std::error::Error>::from("missing fixture value"))
}

struct MemoryTransport {
    files: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl MemoryTransport {
    fn new(entries: &[(&str, &str)]) -> Self {
        let mut files = BTreeMap::new();
        for (path, content) in entries {
            files.insert((*path).to_owned(), content.as_bytes().to_vec());
        }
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

#[test]
fn strict_short_token_answers() -> TestResult {
    let cases: &[(Option<&str>, &str)] = &[
        (Some(" RED 1\n"), "exact"),
        (None, "missing"),
        (Some("  "), "missing"),
        (Some("red  1"), "format_only"),
        (Some("RED\n1"), "format_only"),
        (Some("RED 2"), "wrong_value"),
        (Some("GREEN 1"), "wrong_value"),
        (Some("RED 1 because private"), "wrong_count"),
        (Some("`RED 1`"), "wrong_value"),
    ];
    for (output, expected) in cases {
        assert_eq!(answer::grade_tokens(*output, "RED 1")?, *expected);
    }
    for gold in ["", " RED", "RED  1", "RED\u{0009}1"] {
        assert!(answer::grade_tokens(Some("private"), gold).is_err());
    }
    Ok(())
}

fn property_builds(safe: bool) -> Value {
    json!({
        "base": {
            "a/b": {"cap": true, "marker": false},
            "a": {"b/cap": false, "rows": false}
        },
        "left": {
            "a/b": {"cap": true, "marker": false},
            "a": {"b/cap": true, "rows": false}
        },
        "right": {
            "a/b": {"cap": true, "marker": false},
            "a": {"b/cap": false, "rows": true}
        },
        "joint": {
            "a/b": {"cap": safe, "marker": true},
            "a": {"b/cap": true, "rows": true}
        }
    })
}

#[test]
fn patch_union_tracks_properties_across_composed_repairs() -> TestResult {
    let lost = patch_union::screen_panel(&property_builds(false), false)?;
    assert_eq!(lost.get("lost"), Some(&json!([["a/b", "cap"]])));
    assert_eq!(lost.get("joint_only"), Some(&json!([["a/b", "marker"]])));
    assert_eq!(lost.get("hold").and_then(Value::as_bool), Some(true));
    let safe = patch_union::screen_panel(&property_builds(true), false)?;
    assert_eq!(safe.get("lost"), Some(&json!([])));
    assert_eq!(safe.get("joint_only"), Some(&json!([["a/b", "marker"]])));
    assert_eq!(safe.get("hold").and_then(Value::as_bool), Some(false));
    let plan = json!({"p": ["base", "left", "right", "joint"]});
    assert_eq!(
        patch_union::grades(&plan, &property_builds(false), false)?,
        json!({"p": false})
    );
    assert_eq!(
        patch_union::grades(&plan, &property_builds(true), false)?,
        json!({"p": true})
    );
    assert_eq!(patch_union::grades(&plan, &json!({}), false)?, json!({}));
    assert!(
        patch_union::grades(
            &plan,
            &json!({
                "base": {"a": true},
                "left": {"a": true},
                "right": {"a": true},
                "joint": {"a": true},
                "extra": {"a": true}
            }),
            false
        )
        .is_err()
    );

    let flat = json!({
        "base": {"a": true, "b": false},
        "left": {"a": true, "b": true},
        "right": {"a": false, "b": true},
        "joint": {"a": true, "b": false}
    });
    let flat_report = patch_union::screen_panel(&flat, false)?;
    assert_eq!(flat_report.get("lost"), Some(&json!(["b"])));
    assert_eq!(flat_report.get("hold").and_then(Value::as_bool), Some(true));
    let scored = json!({
        "wins": ["base", "left", "right", "joint"],
        "ties": ["b", "c", "d", "d"]
    });
    let scored_builds = json!({
        "base": {"x": false},
        "left": {"x": false},
        "right": {"x": false},
        "joint": {"x": true},
        "b": {"x": false},
        "c": {"x": false},
        "d": {"x": true}
    });
    assert_eq!(
        patch_union::grades(&scored, &scored_builds, false)?,
        json!({"wins": true, "ties": false})
    );

    let Some(base_object) = property_builds(true).as_object().cloned() else {
        return Err("invalid fixture".into());
    };
    for bad in [
        json!({}),
        json!(true),
        json!({"different": true}),
        json!({"cap": 1}),
        json!({"cap": true, "extra": false}),
        json!({" ": true}),
        Value::Null,
    ] {
        let mut builds = base_object.clone();
        builds.insert(
            "joint".to_owned(),
            json!({"a/b": bad, "a": {"b/cap": true, "rows": true}}),
        );
        assert!(patch_union::screen_panel(&Value::Object(builds), false).is_err());
    }
    let mixed = json!({
        "base": {"a": true},
        "left": {"a": true},
        "right": {"a": true},
        "joint": {"a": {"cap": true}}
    });
    assert!(patch_union::screen_panel(&mixed, false).is_err());
    Ok(())
}

#[test]
fn complete_cases_distinguish_partial_gains_from_solved_tasks() -> TestResult {
    let plan = serde_json::to_string(&json!({"p": ["base", "left", "right", "joint"]}))?;
    let mut arms = Map::new();
    for arm in ["base", "left", "right", "joint"] {
        arms.insert(
            arm.to_owned(),
            json!({"reply": {"fence": arm == "joint", "cap": false}}),
        );
    }
    let panel = serde_json::to_string(&Value::Object(arms.clone()))?;
    let transported =
        MemoryTransport::new(&[("panel.json", panel.as_str()), ("plan.json", plan.as_str())]);
    let outcome = run_with_transport(&arguments(&["patch-union", "panel.json"]), &transported);
    assert_eq!(outcome.exit_code, 0);
    let report = parse_unique(&outcome.stdout)?;
    assert!(report.get("completed_over").is_none());

    for complete in [false, true] {
        if let Some(reply) = arms
            .get_mut("joint")
            .and_then(|arm| arm.get_mut("reply"))
            .and_then(Value::as_object_mut)
        {
            reply.insert("cap".to_owned(), json!(complete));
        }
        let panel = serde_json::to_string(&Value::Object(arms.clone()))?;
        let transported =
            MemoryTransport::new(&[("panel.json", panel.as_str()), ("plan.json", plan.as_str())]);
        let outcome = run_with_transport(
            &arguments(&["patch-union", "panel.json", "--require-complete-gain"]),
            &transported,
        );
        assert_eq!(outcome.exit_code, i32::from(!complete));
        let report = parse_unique(&outcome.stdout)?;
        assert!(report.get("completed_over").is_some());
        let gained = if complete {
            json!(["reply"])
        } else {
            json!([])
        };
        for name in ["base", "left", "right"] {
            assert_eq!(
                report.get("completed_over").and_then(|over| over.get(name)),
                Some(&gained)
            );
        }
        let outcome = run_with_transport(
            &arguments(&[
                "union-grades",
                "plan.json",
                "panel.json",
                "--require-complete-gain",
            ]),
            &transported,
        );
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(parse_unique(&outcome.stdout)?, json!({"p": complete}));
    }

    let strict_panel = Value::Object(arms);
    let strict = patch_union::screen_panel(&strict_panel, true)?;
    assert_eq!(
        strict.get("completed_over"),
        Some(&json!({"base": ["reply"], "left": ["reply"], "right": ["reply"]}))
    );
    let lenient = patch_union::screen_panel(&strict_panel, false)?;
    assert!(lenient.get("completed_over").is_none());
    let plan_value = json!({"p": ["base", "left", "right", "joint"]});
    assert_eq!(
        patch_union::grades(&plan_value, &strict_panel, true)?,
        json!({"p": true})
    );
    Ok(())
}

#[test]
fn complete_gain_needs_each_parent_but_not_a_joint_only_case() -> TestResult {
    let plan = serde_json::to_string(&json!({"p": ["base", "left", "right", "joint"]}))?;
    let cases = json!({
        "a": {"ok": true},
        "b": {"ok": false},
        "c": {"old": true, "new": false}
    });
    let mut builds = Map::new();
    builds.insert("base".to_owned(), cases.clone());
    builds.insert("left".to_owned(), cases);
    builds.insert(
        "right".to_owned(),
        json!({"a": {"ok": false}, "b": {"ok": true}, "c": {"old": true, "new": false}}),
    );
    builds.insert(
        "joint".to_owned(),
        json!({"a": {"ok": true}, "b": {"ok": true}, "c": {"old": true, "new": false}}),
    );
    for preserve in [true, false] {
        if let Some(old) = builds
            .get_mut("joint")
            .and_then(|arm| arm.get_mut("c"))
            .and_then(Value::as_object_mut)
        {
            old.insert("old".to_owned(), json!(preserve));
        }
        let panel = serde_json::to_string(&Value::Object(builds.clone()))?;
        let transported =
            MemoryTransport::new(&[("panel.json", panel.as_str()), ("plan.json", plan.as_str())]);
        let outcome = run_with_transport(
            &arguments(&["patch-union", "panel.json", "--require-complete-gain"]),
            &transported,
        );
        assert_eq!(outcome.exit_code, i32::from(!preserve));
        let report = parse_unique(&outcome.stdout)?;
        assert_eq!(
            report.get("completed_over"),
            Some(&json!({"base": ["b"], "left": ["b"], "right": ["a"]}))
        );
        assert_eq!(report.get("joint_only"), Some(&json!([])));
        let outcome = run_with_transport(
            &arguments(&[
                "union-grades",
                "plan.json",
                "panel.json",
                "--require-complete-gain",
            ]),
            &transported,
        );
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(parse_unique(&outcome.stdout)?, json!({"p": preserve}));
    }
    Ok(())
}

#[test]
fn placement_preserves_failure_directions_and_consumer_obligations() -> TestResult {
    let rows = json!({
        "A": {"a": "0", "b": "0", "c": "0"},
        "B": {"a": "0", "b": "1", "c": "1"},
        "C": {"a": "1", "b": "0", "c": "0"},
        "D": {"a": "1", "b": "1", "c": "1"},
        "E": {"a": "1", "b": "1", "c": "1"}
    });
    let selection = placement::separate(&rows, &json!([]), None, false, false)?;
    assert_eq!(selection.probes, strings(&["a", "b"]));
    assert_eq!(
        selection.classes,
        vec![
            strings(&["A"]),
            strings(&["B"]),
            strings(&["C"]),
            strings(&["D", "E"])
        ]
    );
    let Some(mut misaligned) = rows.as_object().cloned() else {
        return Err("invalid fixture".into());
    };
    misaligned.insert("F".to_owned(), json!({"a": "0"}));
    assert!(
        placement::separate(&Value::Object(misaligned), &json!([]), None, false, false).is_err()
    );

    let required_rows = json!({
        "A": {"file": "A", "folder": "A", "history": "same"},
        "B": {"file": "B", "folder": "B", "history": "same"}
    });
    let pinned = placement::separate(
        &required_rows,
        &json!(["folder", "history"]),
        None,
        false,
        false,
    )?;
    assert_eq!(pinned.probes, strings(&["folder", "history"]));
    assert!(placement::separate(&required_rows, &json!(["unknown"]), None, false, false).is_err());
    assert!(
        placement::separate(&required_rows, &json!({"folder": true}), None, false, false).is_err()
    );

    let ordered = json!({"parent": {"a": "F", "b": "P"}, "edit": {"a": "P", "b": "F"}});
    assert_eq!(
        placement::separate(&ordered, &json!([]), None, false, false)?.probes,
        strings(&["a"])
    );
    assert_eq!(
        placement::separate(&ordered, &json!(["a"]), None, false, true)?.probes,
        strings(&["a", "b"])
    );
    let Some(mut invalid) = ordered.as_object().cloned() else {
        return Err("invalid fixture".into());
    };
    invalid.insert("bad".to_owned(), json!({"a": "P", "b": "?"}));
    assert!(
        placement::separate(&Value::Object(invalid), &json!([]), None, false, true)
            .is_err_and(|error| error.to_string().contains("P or F"))
    );

    let shared = json!({"A": {"a": "F", "b": "F", "c": "P"}, "B": {"a": "F", "b": "F", "c": "P"}});
    let coverage = json!({"a": [], "b": [], "c": ["folder"]});
    let covered = placement::separate(&shared, &json!([]), Some(&coverage), false, true)?;
    assert_eq!(covered.probes, strings(&["a", "c"]));
    assert_eq!(covered.classes, vec![strings(&["A", "B"])]);
    let panel = placement::separate_panel(&json!({
        "variants": shared,
        "coverage": coverage,
        "preserve_failures": true
    }))?;
    assert_eq!(panel.get("probes"), Some(&json!(["a", "c"])));
    assert_eq!(panel.get("classes"), Some(&json!([["A", "B"]])));
    let all_pass = json!({"A": {"a": "P"}, "B": {"a": "P"}});
    assert!(
        placement::separate(&all_pass, &json!([]), None, false, true)?
            .probes
            .is_empty()
    );
    assert!(placement::separate(&all_pass, &json!([]), None, true, false).is_err());

    let axis = json!({
        "p1": ["d", 0],
        "p2": ["d", 1],
        "p3": ["d", 2],
        "p4": ["e", 0]
    });
    let baseline = json!({"p1": "A", "p2": "B", "p3": "B", "p4": "A"});
    assert_eq!(
        placement::transition_pairs(&axis, &baseline)?,
        strings(&["p1", "p2"])
    );
    assert!(placement::transition_pairs(&axis, &json!({"p1": "A"})).is_err());
    let duplicate = json!({"p1": ["d", 0], "p2": ["d", 0], "p3": ["d", 1]});
    assert!(
        placement::transition_pairs(&duplicate, &json!({"p1": "A", "p2": "B", "p3": "B"})).is_err()
    );
    Ok(())
}

#[test]
fn placement_panel_rejects_present_non_boolean_options() -> TestResult {
    let variants = json!({"parent": {"a": "F", "b": "P"}, "edit": {"a": "P", "b": "F"}});
    for value in [Value::Null, json!("true"), json!(1), json!([]), json!({})] {
        for key in ["stratify", "preserve_failures"] {
            let mut panel = Map::new();
            panel.insert("variants".to_owned(), variants.clone());
            panel.insert(key.to_owned(), value.clone());
            assert!(
                placement::separate_panel(&Value::Object(panel)).is_err(),
                "expected non-boolean {key} to be rejected: {value}"
            );
        }
    }
    assert_eq!(
        placement::separate(&variants, &json!(["a"]), None, false, false)?.probes,
        strings(&["a"])
    );
    let malformed = json!({
        "variants": variants.clone(),
        "required": ["a"],
        "preserve_failures": "true"
    });
    assert!(placement::separate_panel(&malformed).is_err());
    assert_eq!(
        placement::separate(&variants, &json!(["a"]), None, false, true)?.probes,
        strings(&["a", "b"])
    );
    Ok(())
}

fn prefixes(entries: &[(i64, &str)]) -> BTreeMap<i64, String> {
    entries
        .iter()
        .map(|(index, prefix)| (*index, (*prefix).to_owned()))
        .collect()
}

struct SplitPlanner;

impl Planner for SplitPlanner {
    fn plan(
        &mut self,
        mut messages: Value,
        tools: Option<Value>,
        route: &PlanRoute<'_>,
    ) -> hermes_evolve_instruments::Result<(Value, Option<Value>)> {
        if route.api_mode != "chat_completions" || route.cache_ttl != "5m" {
            return Err(InstrumentsError::Value("route drift".to_owned()));
        }
        if let Some(message) = messages
            .as_array_mut()
            .and_then(|items| items.first_mut())
            .and_then(Value::as_object_mut)
        {
            message.insert(
                "content".to_owned(),
                json!([
                    {"type": "text", "text": "α\n", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "review"}
                ]),
            );
        }
        Ok((messages, tools))
    }
}

struct IdentityPlanner;

impl Planner for IdentityPlanner {
    fn plan(
        &mut self,
        messages: Value,
        tools: Option<Value>,
        _route: &PlanRoute<'_>,
    ) -> hermes_evolve_instruments::Result<(Value, Option<Value>)> {
        Ok((messages, tools))
    }
}

struct ChangePlanner;

impl Planner for ChangePlanner {
    fn plan(
        &mut self,
        mut messages: Value,
        tools: Option<Value>,
        _route: &PlanRoute<'_>,
    ) -> hermes_evolve_instruments::Result<(Value, Option<Value>)> {
        if let Some(message) = messages
            .as_array_mut()
            .and_then(|items| items.first_mut())
            .and_then(Value::as_object_mut)
        {
            message.insert(
                "content".to_owned(),
                Value::String("replacement".to_owned()),
            );
        }
        Ok((messages, tools))
    }
}

#[test]
fn relay_accepts_only_declared_user_prefix_splits() -> TestResult {
    let url = "https://example.invalid/v1";
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "α\nreview"}]});
    let original_body = body.clone();
    let packet = relay::prepare(
        &body,
        &mut SplitPlanner,
        "provider",
        url,
        "m",
        false,
        "5m",
        Some(&prefixes(&[(0, "α\n")])),
    )?;
    assert_eq!(body, original_body);
    let sent = packet.body()?;
    assert_eq!(
        sent.pointer("/messages/0/content/1/text")
            .and_then(Value::as_str),
        Some("review")
    );
    packet.verify(&sent, "provider", url)?;
    let mut moved = sent.clone();
    let marker = moved["messages"][0]["content"][0]["cache_control"].take();
    moved["messages"][0]["cache_control"] = marker;
    assert!(packet.verify(&moved, "provider", url).is_err());
    for bad in [
        BTreeMap::new(),
        prefixes(&[(0, "α")]),
        prefixes(&[(1, "α\n")]),
        prefixes(&[(-1, "α\n")]),
        prefixes(&[(0, "α\nreview")]),
    ] {
        assert!(
            relay::prepare(
                &body,
                &mut SplitPlanner,
                "provider",
                url,
                "m",
                false,
                "5m",
                Some(&bad)
            )
            .is_err()
        );
    }
    assert!(
        relay::prepare(
            &body,
            &mut SplitPlanner,
            "provider",
            url,
            "m",
            true,
            "5m",
            Some(&prefixes(&[(0, "α\n")]))
        )
        .is_err()
    );

    let plain = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "stream": true
    });
    let packet = relay::prepare(
        &plain,
        &mut IdentityPlanner,
        "provider",
        url,
        "m",
        false,
        "5m",
        None,
    )?;
    assert_eq!(packet.body()?, plain);
    packet.verify(&packet.body()?, "provider", url)?;
    assert!(packet.verify(&plain, "other", url).is_err());
    assert!(
        packet
            .verify(&json!({"model": "m"}), "provider", url)
            .is_err()
    );
    let mut drifted = packet.body()?;
    drifted["stream"] = json!(1);
    assert!(packet.verify(&drifted, "provider", url).is_err());
    for route in [
        ("provider", url, "other"),
        ("provider", "http://localhost:9999/v1", "m"),
        ("", url, "m"),
    ] {
        assert!(
            relay::prepare(
                &plain,
                &mut IdentityPlanner,
                route.0,
                route.1,
                route.2,
                false,
                "5m",
                None
            )
            .is_err()
        );
    }
    assert!(
        relay::prepare(
            &plain,
            &mut ChangePlanner,
            "provider",
            url,
            "m",
            false,
            "5m",
            None
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn relay_refuses_mapped_and_scoped_loopback_destinations() -> TestResult {
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "hello"}]});
    for url in [
        "https://[::ffff:127.0.0.1]/v1",
        "https://[::ffff:7f00:1]/v1",
        "https://[::1%25lo]/v1",
        "https://[::1%lo]/v1",
    ] {
        assert!(
            relay::prepare(
                &body,
                &mut IdentityPlanner,
                "provider",
                url,
                "m",
                false,
                "5m",
                None
            )
            .is_err(),
            "expected local destination to be refused: {url}"
        );
    }
    let mapped = relay::prepare(
        &body,
        &mut IdentityPlanner,
        "provider",
        "https://[::ffff:93.184.216.34]/v1",
        "m",
        false,
        "5m",
        None,
    )?;
    assert_eq!(mapped.base_url(), "https://[::ffff:93.184.216.34]/v1");
    Ok(())
}

#[test]
fn repair_edits_scopes_files_and_distinguishes_bytecode_paths() -> TestResult {
    let temp = tempdir()?;
    let base = temp.path().join("base");
    let work = temp.path().join("work");
    let store = temp.path().join("private");
    for name in [
        "tools/args.py",
        "tools/device/dispatch.py",
        "agent/other.py",
        "tools/config.txt",
    ] {
        write_file(&base, name, "original")?;
    }
    copy_tree(&base, &work)?;
    write_file(&work, "tools/args.py", "fixed")?;
    write_file(&work, "tools/device/dispatch.py", "fixed")?;
    let unscoped = repair_edits::collect(&work, &base);
    assert_eq!(unscoped.get("eligible"), Some(&Value::Bool(false)));
    assert_eq!(unscoped.pointer("/rejected/outside"), Some(&json!(2)));
    let scope = name_set(&["tools/args.py", "tools/device/dispatch.py"]);
    let scoped = repair_edits::collect_scoped(&work, &base, Some(&scope))?;
    assert_eq!(scoped.get("eligible"), Some(&Value::Bool(true)));
    assert_eq!(
        scoped
            .get("patches")
            .and_then(Value::as_object)
            .and_then(|patches| patches.get("tools/args.py"))
            .and_then(Value::as_str),
        Some("fixed")
    );
    let receipt = repair_checkpoint::capture_scoped(&work, &base, &store, 1, Some(&scope))?;
    let address = required(receipt.get("sha256").and_then(Value::as_str))?;
    let recovered = repair_checkpoint::recover(&base, &store, address)?;
    assert_eq!(recovered.len(), 2);
    assert_eq!(
        recovered
            .get("tools/device/dispatch.py")
            .map(String::as_str),
        Some("fixed")
    );
    write_file(&work, "agent/other.py", "extra")?;
    let rejected = repair_edits::collect_scoped(&work, &base, Some(&scope))?;
    assert_eq!(rejected.get("rejected"), Some(&json!({"outside": 1})));
    assert!(rejected.get("sha256").is_none());
    for invalid in [
        BTreeSet::new(),
        name_set(&["tools/missing.py"]),
        name_set(&["tools/config.txt"]),
        name_set(&["../args.py"]),
    ] {
        assert!(
            repair_edits::collect_scoped(&work, &base, Some(&invalid))
                .is_err_and(|error| error.to_string().contains("allowed_files"))
        );
    }
    assert!(
        repair_checkpoint::capture_scoped(&work, &base, &store, 2, Some(&BTreeSet::new())).is_err()
    );

    let temp = tempdir()?;
    let base = temp.path().join("base");
    let work = temp.path().join("work");
    write_file(&base, "agent/a.py", "old = True")?;
    copy_tree(&base, &work)?;
    write_file(&work, "agent/a.py", "new = True")?;
    write_file(&work, "agent/__pycache__/a.cpython-312.pyc", "bytecode")?;
    write_file(&work, "note.pyc", "")?;
    let compiled = repair_edits::collect(&work, &base);
    assert_eq!(
        compiled,
        json!({
            "eligible": false,
            "count": 3,
            "rejected": {"cache_path": 1, "outside": 1}
        })
    );
    fs::remove_dir_all(work.join("agent/__pycache__"))?;
    fs::remove_file(work.join("note.pyc"))?;
    assert_eq!(
        repair_edits::collect(&work, &base).get("eligible"),
        Some(&Value::Bool(true))
    );

    let temp = tempdir()?;
    let base = temp.path().join("base");
    let work = temp.path().join("work");
    for name in ["agent/a.py", "agent/b.py", "agent/c.py"] {
        write_file(&base, name, "old")?;
    }
    copy_tree(&base, &work)?;
    write_file(&work, "agent/a.py", "new\r\n")?;
    assert_eq!(
        repair_edits::collect(&work, &base),
        json!({
            "eligible": true,
            "count": 1,
            "patches": {"agent/a.py": "new\r\n"}
        })
    );
    fs::remove_file(work.join("agent/b.py"))?;
    fs::remove_file(work.join("agent/c.py"))?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(base.join("agent/c.py"), work.join("agent/c.py"))?;
    write_file(&work, "agent/new.py", "")?;
    write_file(&work, "private note", "never export")?;
    #[cfg(unix)]
    assert_eq!(
        repair_edits::collect(&work, &base),
        json!({
            "eligible": false,
            "count": 5,
            "rejected": {
                "deleted": 1,
                "new": 1,
                "link": 1,
                "outside": 1
            }
        })
    );
    #[cfg(not(unix))]
    assert_eq!(
        repair_edits::collect(&work, &base),
        json!({
            "eligible": false,
            "count": 4,
            "rejected": {
                "deleted": 2,
                "new": 1,
                "outside": 1
            }
        })
    );

    let temp = tempdir()?;
    let base = temp.path().join("base");
    let work = temp.path().join("work");
    for name in ["agent/a.py", "agent/b.py", "agent/c.py"] {
        write_file(&base, name, "old")?;
    }
    copy_tree(&base, &work)?;
    write_file(&work, ".git/HEAD", "not a baseline")?;
    assert_eq!(
        repair_edits::collect(&work, &base),
        json!({
            "eligible": false,
            "count": 0,
            "rejected": {"unchanged": 1}
        })
    );
    fs::write(work.join("agent/a.py"), vec![0xff_u8])?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mut permissions = fs::metadata(work.join("agent/b.py"))?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(work.join("agent/b.py"), permissions)?;
    }
    let oversize = usize::try_from(repair_edits::MAX_PATCH_BYTES)?.saturating_add(1);
    fs::write(work.join("agent/c.py"), vec![b'x'; oversize])?;
    #[cfg(unix)]
    assert_eq!(
        repair_edits::collect(&work, &base),
        json!({
            "eligible": false,
            "count": 3,
            "rejected": {
                "encoding": 1,
                "mode": 1,
                "oversize": 1
            }
        })
    );
    #[cfg(not(unix))]
    assert_eq!(
        repair_edits::collect(&work, &base),
        json!({
            "eligible": false,
            "count": 2,
            "rejected": {
                "encoding": 1,
                "oversize": 1
            }
        })
    );
    Ok(())
}

#[test]
fn repair_checkpoint_regrades_distinct_candidates_within_budget() -> TestResult {
    let temp = tempdir()?;
    let base = temp.path().join("base");
    let work = temp.path().join("work");
    let store = temp.path().join("private");
    write_file(&base, "agent/a.py", "original")?;
    copy_tree(&base, &work)?;
    let mut receipts = Vec::new();
    for (step, value) in ["old", "working", "bad", "bad"].iter().enumerate() {
        write_file(&work, "agent/a.py", *value)?;
        receipts.push(repair_checkpoint::capture(
            &work,
            &base,
            &store,
            i64::try_from(step)?,
        )?);
    }
    write_file(&work, "unexpected", "")?;
    receipts.push(repair_checkpoint::capture(&work, &base, &store, 4)?);
    let receipts_value = Value::Array(receipts.clone());
    let contract = digest('a');
    let calls: RefCell<Vec<String>> = RefCell::new(Vec::new());
    let verify = |edits: &BTreeMap<String, String>, supplied: &str| -> VResult<bool> {
        let value = edits.get("agent/a.py").cloned().unwrap_or_default();
        calls.borrow_mut().push(value.clone());
        Ok(value == "working" && supplied == contract.as_str())
    };
    assert!(
        repair_checkpoint::recover_verified(&base, &store, &receipts_value, &contract, &verify, 1)?
            .is_none()
    );
    let found =
        repair_checkpoint::recover_verified(&base, &store, &receipts_value, &contract, &verify, 2)?;
    let Some(found) = found else {
        return Err("missing recovered candidate".into());
    };
    assert_eq!(
        found.get("decision").and_then(Value::as_str),
        Some("candidate_only")
    );
    assert_eq!(found.get("step").and_then(Value::as_i64), Some(1));
    assert_eq!(found.get("checks").and_then(Value::as_u64), Some(2));
    assert_eq!(
        found.get("sha256").and_then(Value::as_str),
        receipts[1].get("sha256").and_then(Value::as_str)
    );
    assert_eq!(
        found.get("contract").and_then(Value::as_str),
        Some(contract.as_str())
    );
    assert_eq!(
        calls.borrow().clone(),
        vec!["bad".to_owned(), "bad".to_owned(), "working".to_owned()]
    );
    assert!(
        repair_checkpoint::recover_verified(
            &base,
            &store,
            &receipts_value,
            &digest('b'),
            &verify,
            3
        )?
        .is_none()
    );
    let mut reversed = receipts.clone();
    reversed.reverse();
    assert!(
        repair_checkpoint::recover_verified(
            &base,
            &store,
            &Value::Array(reversed),
            &contract,
            &verify,
            2
        )
        .is_err()
    );
    assert!(
        repair_checkpoint::recover_verified(&base, &store, &receipts_value, &contract, &verify, 0)
            .is_err()
    );
    assert!(
        repair_checkpoint::recover_verified(
            &base,
            &store,
            &json!([{"step": true, "eligible": false, "count": 0, "rejected": {"unchanged": 1}}]),
            &contract,
            &verify,
            1
        )
        .is_err()
    );
    assert!(
        repair_checkpoint::recover_verified(
            &base,
            &store,
            &Value::Array(Vec::new()),
            &contract,
            &verify,
            1
        )?
        .is_none()
    );

    let temp = tempdir()?;
    let base = temp.path().join("base");
    let work = temp.path().join("work");
    let store = temp.path().join("private");
    write_file(&base, "agent/a.py", "original")?;
    copy_tree(&base, &work)?;
    write_file(&work, "agent/a.py", "changed")?;
    let row = repair_checkpoint::capture(&work, &base, &store, 1)?;
    let row_value = json!([row.clone()]);
    let failing = |_: &BTreeMap<String, String>, _: &str| -> VResult<bool> {
        Err(VerificationError::Value("sandbox failed".to_owned()))
    };
    assert!(
        repair_checkpoint::recover_verified(&base, &store, &row_value, &digest('a'), &failing, 1)
            .is_err()
    );
    let store_path = store.clone();
    let Some(checkpoint) = row.get("sha256").and_then(Value::as_str).map(str::to_owned) else {
        return Err("missing checkpoint address".into());
    };
    let damaged = move |_: &BTreeMap<String, String>, _: &str| -> VResult<bool> {
        fs::write(store_path.join(&checkpoint), b"tampered")?;
        Ok(true)
    };
    let error = required(
        repair_checkpoint::recover_verified(&base, &store, &row_value, &digest('a'), &damaged, 1)
            .err(),
    )?;
    assert!(error.to_string().contains("checkpoint content changed"));
    Ok(())
}

#[test]
fn repair_curve_distinguishes_milestones_from_censored_budgets() -> TestResult {
    let rows = json!([
        {"request": 1, "usd_nano": 2, "state": "pass"},
        {"request": 2, "usd_nano": 8, "state": "unknown"}
    ]);
    let points = repair_curve::curve(&rows, false, &[1, 2, 3])?;
    assert_eq!(
        points.pointer("/0/status").and_then(Value::as_str),
        Some("prefix")
    );
    assert_eq!(
        points.pointer("/1/status").and_then(Value::as_str),
        Some("interrupted")
    );
    assert_eq!(
        points.pointer("/2/status").and_then(Value::as_str),
        Some("censored")
    );
    assert_eq!(
        points.pointer("/2/requests").and_then(Value::as_u64),
        Some(2)
    );
    assert_eq!(
        points.pointer("/2/spent_nano").and_then(Value::as_u64),
        Some(10)
    );
    assert_eq!(
        points.pointer("/2/first_pass").and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(points.pointer("/2/first_loss"), Some(&Value::Null));
    assert_eq!(points.pointer("/2/verified_submission"), Some(&Value::Null));
    for bad in [
        json!([]),
        json!([
            {"request": 2, "usd_nano": 8, "state": "unknown"},
            {"request": 1, "usd_nano": 2, "state": "pass"}
        ]),
        json!([
            {"request": 1, "usd_nano": 2, "state": "pass"},
            {"request": 2, "usd_nano": true, "state": "unknown"}
        ]),
        json!([
            {"request": 1, "usd_nano": 2, "state": "unknown"},
            {"request": 2, "usd_nano": 8, "state": "pass"}
        ]),
    ] {
        assert!(repair_curve::curve(&bad, false, &[8]).is_err());
    }
    assert!(repair_curve::curve(&rows, true, &[8]).is_err());
    for limits in [Vec::new(), vec![0], vec![-1], vec![2, 2], vec![3, 2]] {
        assert!(repair_curve::curve(&rows, false, &limits).is_err());
    }

    let graded = json!([
        {"request": 1, "usd_nano": 1, "state": "ineligible"},
        {"request": 2, "usd_nano": 2, "state": "pass"},
        {"request": 3, "usd_nano": 3, "state": "fail"},
        {"request": 4, "usd_nano": 4, "state": "pass"}
    ]);
    let points = repair_curve::curve(&graded, true, &[1, 2, 3, 8])?;
    assert_eq!(points.pointer("/0/first_pass"), Some(&Value::Null));
    assert_eq!(
        points.pointer("/1/first_pass").and_then(Value::as_u64),
        Some(2)
    );
    assert_eq!(
        points.pointer("/1/first_pass_nano").and_then(Value::as_u64),
        Some(3)
    );
    assert_eq!(
        points.pointer("/1/status").and_then(Value::as_str),
        Some("prefix")
    );
    assert_eq!(points.pointer("/1/verified_submission"), Some(&Value::Null));
    assert_eq!(
        points.pointer("/2/first_loss").and_then(Value::as_u64),
        Some(3)
    );
    assert_eq!(
        points.pointer("/3/status").and_then(Value::as_str),
        Some("completed")
    );
    assert_eq!(
        points.pointer("/3/verified_submission"),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        points.pointer("/3/spent_nano").and_then(Value::as_u64),
        Some(10)
    );
    let truncated_rows = Value::Array(
        graded
            .as_array()
            .map(|items| items.iter().take(3).cloned().collect())
            .unwrap_or_default(),
    );
    let truncated = repair_curve::curve(&truncated_rows, true, &[3])?;
    assert_eq!(
        truncated.pointer("/0/verified_submission"),
        Some(&Value::Bool(false))
    );
    let defaulted = repair_curve::curve_default(&graded, true)?;
    assert_eq!(
        defaulted.as_array().map(|items| items.len()),
        Some(repair_curve::DEFAULT_LIMITS.len())
    );
    Ok(())
}

#[test]
fn repair_transitions_classify_content_changes_without_leaking_them() -> TestResult {
    let temp = tempdir()?;
    let base = temp.path().join("base");
    let work = temp.path().join("work");
    let store = temp.path().join("private");
    write_file(&base, "agent/a.py", "original")?;
    write_file(&base, "agent/b.py", "original")?;
    copy_tree(&base, &work)?;
    let mut rows = Vec::new();
    for (step, value) in [
        "original", "secret", "secret", "other", "secret", "original",
    ]
    .iter()
    .enumerate()
    {
        write_file(&work, "agent/a.py", *value)?;
        rows.push(repair_checkpoint::capture(
            &work,
            &base,
            &store,
            i64::try_from(step)?,
        )?);
    }
    write_file(&work, "agent/a.py", "secret")?;
    write_file(&work, "agent/b.py", "changed")?;
    rows.push(repair_checkpoint::capture(&work, &base, &store, 6)?);
    fs::remove_file(work.join("agent/b.py"))?;
    rows.push(repair_checkpoint::capture(&work, &base, &store, 7)?);
    write_file(&work, "agent/b.py", "changed")?;
    for step in [8_i64, 10, 11] {
        rows.push(repair_checkpoint::capture(&work, &base, &store, step)?);
    }
    let report = repair_transitions::transitions(&base, &store, &Value::Array(rows.clone()))?;
    let events: Vec<&str> = report
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|row| row.get("event").and_then(Value::as_str))
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(
        events,
        [
            "initial",
            "new",
            "repeat",
            "new",
            "return",
            "restore",
            "new",
            "unobserved",
            "unknown",
            "unknown",
            "repeat"
        ]
    );
    let changed: Vec<Option<u64>> = report
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|row| row.get("changed_files").and_then(Value::as_u64))
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(
        changed,
        [
            None,
            Some(1),
            Some(0),
            Some(1),
            Some(1),
            Some(1),
            Some(2),
            None,
            None,
            None,
            Some(0)
        ]
    );
    let text = serde_json::to_string(&report)?;
    assert!(!text.contains("secret"));
    assert!(!text.contains("a.py"));
    let Some(address) = rows[1].get("sha256").and_then(Value::as_str) else {
        return Err("missing checkpoint address".into());
    };
    assert!(!text.contains(address));

    let valid = rows[1].clone();
    for bad in [
        json!([valid.clone(), valid.clone()]),
        json!([{"step": true, "eligible": false, "count": 0, "rejected": {"unchanged": 1}}]),
        json!([{"step": 1, "eligible": true, "count": 2, "sha256": digest('a')}]),
        json!([{"step": 1, "eligible": false, "sha256": digest('a')}]),
        json!([{"step": 1, "eligible": false, "count": 1, "rejected": {"unchanged": 1}}]),
        json!([{"step": 1, "eligible": false}]),
        json!([{"step": 1, "rejected": {"unchanged": 1}}]),
        json!([]),
        json!({}),
    ] {
        assert!(repair_transitions::transitions(&base, &store, &bad).is_err());
    }
    fs::write(store.join(address), b"{}")?;
    assert!(
        repair_transitions::transitions(&base, &store, &Value::Array(vec![valid]))
            .is_err_and(|error| error.to_string().contains("content changed"))
    );
    Ok(())
}

fn retry_receipt(source: &str, failed: bool, broad: bool) -> Value {
    let outcome = if failed { "failed" } else { "passed" };
    let mut nodes = Map::new();
    nodes.insert("focused".to_owned(), json!([["call", "passed"]]));
    if broad {
        nodes.insert("related".to_owned(), json!([["call", outcome]]));
    }
    json!({
        "report": {
            "nodes": Value::Object(nodes),
            "failed": [],
            "covered": ["focused"],
            "exit": i32::from(failed),
            "source_unchanged": true,
            "source_sha256": source
        },
        "stages": [i32::from(failed), 0],
        "shell_exit": 0
    })
}

#[test]
fn retry_feedback_exposes_only_public_failure_labels() -> TestResult {
    let source = digest('a');
    let visible = json!({"focused": "routing"});
    assert!(
        scope_evidence::retry_feedback(
            &source,
            &retry_receipt(&source, true, true),
            &visible,
            None
        )?
        .is_empty()
    );
    assert!(
        scope_evidence::retry_feedback(
            &source,
            &retry_receipt(&source, false, true),
            &visible,
            None
        )?
        .is_empty()
    );
    let mut failing = retry_receipt(&source, true, true);
    let Some(report) = failing.get_mut("report").and_then(Value::as_object_mut) else {
        return Err("invalid fixture".into());
    };
    report.insert("nodes".to_owned(), json!({"focused": [["call", "failed"]]}));
    report.insert("failed".to_owned(), json!(["focused"]));
    report.insert(
        "traceback".to_owned(),
        json!("FAILED related[private-value]"),
    );
    assert_eq!(
        scope_evidence::retry_feedback(&source, &failing, &visible, None)?,
        strings(&["routing"])
    );
    for policy in [
        json!({"focused": "raw\ntext"}),
        json!({"absent": "routing"}),
        json!({"focused": "x".repeat(65)}),
        json!({}),
    ] {
        assert!(
            scope_evidence::retry_feedback(
                &source,
                &retry_receipt(&source, true, true),
                &policy,
                None
            )
            .is_err()
        );
    }
    assert!(
        scope_evidence::retry_feedback(
            &digest('b'),
            &retry_receipt(&source, true, true),
            &visible,
            None
        )
        .is_err()
    );
    let mut duplicated = retry_receipt(&source, true, true);
    let Some(report) = duplicated.get_mut("report").and_then(Value::as_object_mut) else {
        return Err("invalid fixture".into());
    };
    report.insert(
        "nodes".to_owned(),
        json!({
            "focused": [["call", "failed"]],
            "related": [["call", "failed"]]
        }),
    );
    report.insert("covered".to_owned(), json!(["focused", "related"]));
    report.insert("failed".to_owned(), json!(["focused", "related"]));
    assert_eq!(
        scope_evidence::retry_feedback(
            &source,
            &duplicated,
            &json!({"focused": "same", "related": "same"}),
            None
        )?,
        strings(&["same"])
    );

    let site_visible = json!({"related": "rows"});
    let expected = json!({"related": digest('b')});
    assert!(
        scope_evidence::retry_feedback(
            &source,
            &retry_receipt(&source, true, true),
            &site_visible,
            Some(&expected)
        )
        .is_err()
    );
    let mut sited = retry_receipt(&source, true, true);
    {
        let Some(report) = sited.get_mut("report").and_then(Value::as_object_mut) else {
            return Err("invalid fixture".into());
        };
        report.insert("failure_sites".to_owned(), json!({"related": digest('c')}));
    }
    assert!(
        scope_evidence::retry_feedback(&source, &sited, &site_visible, Some(&expected))?.is_empty()
    );
    let Some(report) = sited.get_mut("report").and_then(Value::as_object_mut) else {
        return Err("invalid fixture".into());
    };
    report.insert("failure_sites".to_owned(), json!({"related": digest('b')}));
    assert_eq!(
        scope_evidence::retry_feedback(&source, &sited, &site_visible, Some(&expected))?,
        strings(&["rows"])
    );
    for invalid in [
        json!({}),
        json!({"related": ""}),
        json!({"related": digest('b'), "hidden": digest('c')}),
    ] {
        assert!(
            scope_evidence::retry_feedback(&source, &sited, &site_visible, Some(&invalid)).is_err()
        );
    }
    Ok(())
}

#[test]
fn retry_feedback_ordered_preserves_declared_policy_order() -> TestResult {
    let source = digest('a');
    let mut receipt = retry_receipt(&source, true, true);
    let Some(report) = receipt.get_mut("report").and_then(Value::as_object_mut) else {
        return Err("invalid fixture".into());
    };
    report.insert(
        "nodes".to_owned(),
        json!({"z": [["call", "failed"]], "a": [["call", "failed"]]}),
    );
    report.insert("covered".to_owned(), json!(["z", "a"]));
    report.insert("failed".to_owned(), json!(["z", "a"]));
    assert_eq!(
        scope_evidence::retry_feedback_ordered(
            &source,
            &receipt,
            &[("z", "first"), ("a", "second")],
            None
        )?,
        strings(&["first", "second"])
    );
    assert!(
        scope_evidence::retry_feedback_ordered(
            &source,
            &receipt,
            &[("z", "first"), ("z", "second")],
            None
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn witness_insertions_cross_fixtures_without_partial_panels() -> TestResult {
    let seeds = vec![
        strings(&["batch", "reason"]),
        strings(&["call"]),
        strings(&["call"]),
    ];
    let events = ["batch", "reason", "call"];
    let mut expected = BTreeSet::new();
    for seed in &seeds {
        for index in 0..=seed.len() {
            for event in events {
                let mut case = seed.clone();
                case.insert(index, event.to_owned());
                expected.insert(case);
            }
        }
    }
    for seed in &seeds {
        expected.remove(seed);
    }
    let expected: Vec<Vec<String>> = expected.into_iter().collect();
    assert_eq!(
        witness_selection::insertions(&seeds, expected.len())?,
        expected
    );
    let mut reversed = seeds.clone();
    reversed.reverse();
    assert_eq!(
        witness_selection::insertions(&reversed, expected.len())?,
        expected
    );
    assert!(expected.contains(&strings(&["batch", "batch", "reason"])));
    assert_eq!(
        witness_selection::insertions(&[strings(&["a"]), strings(&["a", "a"])], 1)?,
        vec![strings(&["a", "a", "a"])]
    );
    assert!(witness_selection::insertions(&seeds, expected.len() - 1).is_err());
    assert!(witness_selection::insertions(&[strings(&["a", "b"])], 1).is_err());
    assert!(witness_selection::insertions(&seeds, 0).is_err());
    assert!(witness_selection::insertions(&[], 1).is_err());
    assert!(witness_selection::insertions(&[Vec::new()], 1).is_err());
    assert!(witness_selection::insertions(&[strings(&[" "])], 1).is_err());
    assert!(witness_selection::insertions(&[strings(&[""])], 1).is_err());

    let panel = witness_selection::insertions_panel(
        &json!([["batch", "reason"], ["call"]]),
        &json!(expected.len()),
    )?;
    assert_eq!(panel, json!(expected));
    for malformed in [
        json!([]),
        json!([[]]),
        json!(["ab"]),
        json!([[" "]]),
        json!([[null]]),
        json!([["a"], [[1]]]),
    ] {
        assert!(witness_selection::insertions_panel(&malformed, &json!(10)).is_err());
    }
    for limit in [json!(true), json!(0), json!(-1), json!(1.5)] {
        assert!(witness_selection::insertions_panel(&json!([["a", "b"]]), &limit).is_err());
    }
    Ok(())
}

fn matched_arm(id: &str, cost: i64, decision: &str) -> Value {
    json!({
        "verified": true,
        "receipts": [{
            "id": id,
            "provider": "p",
            "models": ["m"],
            "prompt": 9,
            "output": 4,
            "cost": cost,
            "exposed": 1,
            "decision_sha256": decision
        }]
    })
}

fn exposed_arm(prefix: &str, costs: &[i64], exposed_index: usize) -> Value {
    let receipts: Vec<Value> = costs
        .iter()
        .enumerate()
        .map(|(index, cost)| {
            let exposed = if index == exposed_index { 1 } else { 0 };
            json!({
                "id": format!("{prefix}{index}"),
                "provider": "p",
                "models": ["m"],
                "prompt": 9,
                "output": 4,
                "cost": cost,
                "exposed": exposed
            })
        })
        .collect();
    json!({"verified": true, "receipts": receipts})
}

fn matched_pairs(decision: &str) -> Value {
    json!([
        {
            "id": "0", "family": "0", "stratum": "all",
            "control": matched_arm("c0", 5, decision),
            "variant": matched_arm("v0", 2, decision)
        },
        {
            "id": "1", "family": "1", "stratum": "all",
            "control": matched_arm("c1", 5, decision),
            "variant": matched_arm("v1", 2, decision)
        }
    ])
}

fn receipt_at<'a>(
    pairs: &'a mut Value,
    pair: usize,
    arm: &str,
    index: usize,
) -> Option<&'a mut Map<String, Value>> {
    pairs
        .get_mut(pair)?
        .get_mut(arm)?
        .get_mut("receipts")?
        .get_mut(index)?
        .as_object_mut()
}

#[test]
fn workload_mix_matches_decisions_and_holds_cache_imbalance() -> TestResult {
    let decision_a = digest('a');
    let decision_b = digest('b');
    let weights = json!({"all": 1});
    let options = workload_mix::ScreenOptions {
        require_matched_decisions: true,
        ..workload_mix::ScreenOptions::default()
    };
    let mut pairs = matched_pairs(&decision_a);
    let report = workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)?;
    assert_eq!(report.get("decision_drift"), Some(&json!([])));
    assert_eq!(report.get("hold").and_then(Value::as_bool), Some(false));
    let Some(receipt) = receipt_at(&mut pairs, 0, "variant", 0) else {
        return Err("missing receipt".into());
    };
    receipt.insert("decision_sha256".to_owned(), json!(decision_b));
    let drift = workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)?;
    assert_eq!(drift.get("decision_drift"), Some(&json!(["0"])));
    assert_eq!(drift.get("hold").and_then(Value::as_bool), Some(true));
    assert_eq!(
        drift
            .get("post_exposure")
            .and_then(|post| post.get("observed_saving"))
            .and_then(Value::as_f64),
        Some(3.0)
    );
    let Some(receipt) = receipt_at(&mut pairs, 0, "variant", 0) else {
        return Err("missing receipt".into());
    };
    receipt.insert("decision_sha256".to_owned(), json!("invalid"));
    assert!(
        workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)
            .is_err_and(|error| error.to_string().contains("decision_sha256"))
    );
    let Some(receipt) = receipt_at(&mut pairs, 0, "variant", 0) else {
        return Err("missing receipt".into());
    };
    receipt.remove("decision_sha256");
    assert!(workload_mix::screen_with_options("m", "p", &pairs, &weights, &options).is_err());
    let Some(receipt) = receipt_at(&mut pairs, 0, "variant", 0) else {
        return Err("missing receipt".into());
    };
    receipt.insert("decision_sha256".to_owned(), json!(decision_a));
    receipt.insert("exposed".to_owned(), json!(0));
    let unmatched = workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)?;
    assert_eq!(unmatched.get("unmatched_exposure"), Some(&json!(["0"])));
    assert_eq!(unmatched.get("hold").and_then(Value::as_bool), Some(true));
    let Some(receipt) = receipt_at(&mut pairs, 0, "variant", 0) else {
        return Err("missing receipt".into());
    };
    receipt.remove("exposed");
    assert!(workload_mix::screen_with_options("m", "p", &pairs, &weights, &options).is_err());
    assert!(
        workload_mix::screen_with_options(
            "m",
            "p",
            &pairs,
            &weights,
            &workload_mix::ScreenOptions {
                max_cache_delta_tokens: Some(-1),
                ..workload_mix::ScreenOptions::default()
            }
        )
        .is_err()
    );
    Ok(())
}

fn cached_arm(key: &str, main_cost: i64, cached: i64, written: i64, decision: &str) -> Value {
    json!({
        "verified": true,
        "receipts": [
            {
                "id": format!("{key}pre"),
                "provider": "p",
                "models": ["m"],
                "prompt": 100,
                "output": 2,
                "cost": 1,
                "exposed": 0
            },
            {
                "id": format!("{key}main"),
                "provider": "p",
                "models": ["m"],
                "prompt": 100,
                "output": 2,
                "cost": main_cost,
                "exposed": 1,
                "decision_sha256": decision,
                "cache": {"cached_tokens": cached, "cache_write_tokens": written}
            },
            {
                "id": format!("{key}retry"),
                "provider": "p",
                "models": ["m"],
                "prompt": 100,
                "output": 2,
                "cost": 1,
                "exposed": 0
            }
        ]
    })
}

fn cached_pairs(decision: &str, variant_cache: (i64, i64)) -> Value {
    json!([
        {
            "id": "0", "family": "0", "stratum": "all",
            "control": cached_arm("c", 5, 70, 20, decision),
            "variant": cached_arm("v", 2, variant_cache.0, variant_cache.1, decision)
        },
        {
            "id": "1", "family": "1", "stratum": "all",
            "control": cached_arm("c1", 5, 70, 20, decision),
            "variant": cached_arm("v1", 2, 70, 20, decision)
        }
    ])
}

#[test]
fn workload_mix_keeps_pre_exposure_regressions_visible() -> TestResult {
    let pair = |id: &str| {
        json!({
            "id": id,
            "family": id,
            "stratum": "all",
            "control": exposed_arm(&format!("c{id}"), &[10, 5], 1),
            "variant": exposed_arm(&format!("v{id}"), &[1, 3, 3], 1)
        })
    };
    let pairs = json!([pair("0"), pair("1")]);
    let weights = json!({"all": 1});
    let report = workload_mix::screen("m", "p", &pairs, &weights, 0)?;
    assert_eq!(
        report.get("observed_saving").and_then(Value::as_f64),
        Some(8.0)
    );
    assert_eq!(report.get("hold").and_then(Value::as_bool), Some(true));
    assert_eq!(
        report
            .get("post_exposure")
            .and_then(|post| post.get("observed_saving"))
            .and_then(Value::as_f64),
        Some(-1.0)
    );
    assert_eq!(
        report
            .get("post_exposure")
            .and_then(|post| post.get("hold"))
            .and_then(Value::as_bool),
        Some(true)
    );
    let floored = workload_mix::screen("m", "p", &pairs, &weights, 70)?;
    assert_eq!(
        floored.get("weighted_saving").and_then(Value::as_f64),
        Some(8.0)
    );
    assert_eq!(floored.get("hold").and_then(Value::as_bool), Some(true));
    assert_eq!(
        floored
            .get("post_exposure")
            .and_then(|post| post.get("hold"))
            .and_then(Value::as_bool),
        Some(true)
    );
    for bad in [json!(-1), json!("1"), json!(true), Value::Null] {
        let mut invalid = pairs.clone();
        let Some(receipt) = receipt_at(&mut invalid, 1, "variant", 1) else {
            return Err("missing receipt".into());
        };
        receipt.insert("exposed".to_owned(), bad);
        assert!(
            workload_mix::screen("m", "p", &invalid, &weights, 0)
                .is_err_and(|error| error.to_string().contains("exposed"))
        );
    }
    Ok(())
}

#[test]
fn workload_mix_balances_first_exposure_cache_counts() -> TestResult {
    let decision = digest('a');
    let weights = json!({"all": 1});
    let options = workload_mix::ScreenOptions {
        require_matched_decisions: true,
        max_cache_delta_tokens: Some(2),
        ..workload_mix::ScreenOptions::default()
    };
    let mut pairs = cached_pairs(&decision, (70, 20));
    let clean = workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)?;
    assert_eq!(clean.get("cache_drift"), Some(&json!([])));
    assert_eq!(clean.get("hold").and_then(Value::as_bool), Some(false));
    let Some(cache) = receipt_at(&mut pairs, 0, "variant", 1)
        .and_then(|receipt| receipt.get_mut("cache"))
        .and_then(Value::as_object_mut)
    else {
        return Err("missing cache".into());
    };
    cache.insert("cached_tokens".to_owned(), json!(72));
    cache.insert("cache_write_tokens".to_owned(), json!(18));
    assert_eq!(
        workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)?.get("cache_drift"),
        Some(&json!([]))
    );
    let Some(cache) = receipt_at(&mut pairs, 0, "variant", 1)
        .and_then(|receipt| receipt.get_mut("cache"))
        .and_then(Value::as_object_mut)
    else {
        return Err("missing cache".into());
    };
    cache.insert("cached_tokens".to_owned(), json!(73));
    let drift = workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)?;
    assert_eq!(drift.get("cache_drift"), Some(&json!(["0"])));
    assert_eq!(drift.get("hold").and_then(Value::as_bool), Some(true));
    assert_eq!(
        drift
            .get("post_exposure")
            .and_then(|post| post.get("observed_saving"))
            .and_then(Value::as_f64),
        Some(3.0)
    );
    let Some(cache) = receipt_at(&mut pairs, 0, "variant", 1)
        .and_then(|receipt| receipt.get_mut("cache"))
        .and_then(Value::as_object_mut)
    else {
        return Err("missing cache".into());
    };
    cache.insert("cached_tokens".to_owned(), json!(70));
    cache.insert("cache_write_tokens".to_owned(), json!(17));
    assert_eq!(
        workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)?.get("cache_drift"),
        Some(&json!(["0"]))
    );
    let Some(cache) = receipt_at(&mut pairs, 0, "variant", 1)
        .and_then(|receipt| receipt.get_mut("cache"))
        .and_then(Value::as_object_mut)
    else {
        return Err("missing cache".into());
    };
    cache.remove("cache_write_tokens");
    assert!(
        workload_mix::screen_with_options("m", "p", &pairs, &weights, &options)
            .is_err_and(|error| error.to_string().contains("cache_write_tokens"))
    );
    let Some(report) = workload_mix::screen_with_options(
        "m",
        "p",
        &pairs,
        &weights,
        &workload_mix::ScreenOptions {
            require_matched_decisions: true,
            ..workload_mix::ScreenOptions::default()
        },
    )
    .ok() else {
        return Err("missing report".into());
    };
    assert!(report.get("cache_drift").is_none());
    let exposed = workload_mix::screen("m", "p", &pairs, &weights, 0)?;
    assert!(exposed.get("decision_drift").is_none());
    assert!(exposed.get("cache_drift").is_none());
    assert_eq!(exposed.get("unmatched_exposure"), Some(&json!([])));
    Ok(())
}

#[test]
fn workload_mix_rejects_savings_that_report_as_zero() -> TestResult {
    let price = parse_decimal("1.00000000000000001")?;
    let pairs = json!([
        {
            "id": "a", "family": "a", "stratum": "all",
            "control": {
                "verified": true,
                "receipts": [{
                    "id": "ca", "provider": "p", "models": ["m"],
                    "prompt": 10, "output": 2, "cost": price.clone()
                }]
            },
            "variant": {
                "verified": true,
                "receipts": [{
                    "id": "va", "provider": "p", "models": ["m"],
                    "prompt": 10, "output": 2, "cost": 1
                }]
            }
        },
        {
            "id": "b", "family": "b", "stratum": "all",
            "control": {
                "verified": true,
                "receipts": [{
                    "id": "cb", "provider": "p", "models": ["m"],
                    "prompt": 10, "output": 2, "cost": json!(price.clone())
                }]
            },
            "variant": {
                "verified": true,
                "receipts": [{
                    "id": "vb", "provider": "p", "models": ["m"],
                    "prompt": 10, "output": 2, "cost": 1
                }]
            }
        }
    ]);
    let report = workload_mix::screen("m", "p", &pairs, &json!({"all": 1}), 0)?;
    assert_eq!(
        report.get("weighted_saving").and_then(Value::as_f64),
        Some(1e-17)
    );
    let tiny = parse_decimal(&format!("1.{}1", "0".repeat(399)))?;
    let tiny_pairs = json!([
        {
            "id": "a", "family": "a", "stratum": "all",
            "control": {
                "verified": true,
                "receipts": [{
                    "id": "ca", "provider": "p", "models": ["m"],
                    "prompt": 10, "output": 2, "cost": tiny.clone()
                }]
            },
            "variant": {
                "verified": true,
                "receipts": [{
                    "id": "va", "provider": "p", "models": ["m"],
                    "prompt": 10, "output": 2, "cost": 1
                }]
            }
        },
        {
            "id": "b", "family": "b", "stratum": "all",
            "control": {
                "verified": true,
                "receipts": [{
                    "id": "cb", "provider": "p", "models": ["m"],
                    "prompt": 10, "output": 2, "cost": json!(tiny.clone())
                }]
            },
            "variant": {
                "verified": true,
                "receipts": [{
                    "id": "vb", "provider": "p", "models": ["m"],
                    "prompt": 10, "output": 2, "cost": 1
                }]
            }
        }
    ]);
    assert!(
        workload_mix::screen("m", "p", &tiny_pairs, &json!({"all": 1}), 0)
            .is_err_and(|error| error.to_string().contains("underflow"))
    );
    Ok(())
}

#[test]
fn cli_wires_property_union_and_workload_options() -> TestResult {
    let panel = serde_json::to_string(&property_builds(false))?;
    let safe_panel = serde_json::to_string(&property_builds(true))?;
    let plan = serde_json::to_string(&json!({"p": ["base", "left", "right", "joint"]}))?;
    let transported = MemoryTransport::new(&[
        ("panel.json", panel.as_str()),
        ("safe.json", safe_panel.as_str()),
        ("plan.json", plan.as_str()),
    ]);
    let outcome = run_with_transport(&arguments(&["patch-union", "panel.json"]), &transported);
    assert_eq!(outcome.exit_code, 1);
    let report = parse_unique(&outcome.stdout)?;
    assert_eq!(report.get("lost"), Some(&json!([["a/b", "cap"]])));
    let outcome = run_with_transport(&arguments(&["patch-union", "safe.json"]), &transported);
    assert_eq!(outcome.exit_code, 0);
    let outcome = run_with_transport(
        &arguments(&["union-grades", "plan.json", "panel.json"]),
        &transported,
    );
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(parse_unique(&outcome.stdout)?, json!({"p": false}));

    let price = format!("1.{}1", "0".repeat(399));
    let panel = format!(
        concat!(
            "{{\"model\":\"m\",\"provider\":\"p\",\"weights\":{{\"all\":1}},\"pairs\":[",
            "{{\"id\":\"a\",\"family\":\"a\",\"stratum\":\"all\",",
            "\"control\":{{\"verified\":true,\"receipts\":[{{\"id\":\"ca\",\"provider\":\"p\",",
            "\"models\":[\"m\"],\"prompt\":10,\"output\":2,\"cost\":{price}}}]}},",
            "\"variant\":{{\"verified\":true,\"receipts\":[{{\"id\":\"va\",\"provider\":\"p\",",
            "\"models\":[\"m\"],\"prompt\":10,\"output\":2,\"cost\":1}}]}}}},",
            "{{\"id\":\"b\",\"family\":\"b\",\"stratum\":\"all\",",
            "\"control\":{{\"verified\":true,\"receipts\":[{{\"id\":\"cb\",\"provider\":\"p\",",
            "\"models\":[\"m\"],\"prompt\":10,\"output\":2,\"cost\":{price}}}]}},",
            "\"variant\":{{\"verified\":true,\"receipts\":[{{\"id\":\"vb\",\"provider\":\"p\",",
            "\"models\":[\"m\"],\"prompt\":10,\"output\":2,\"cost\":1}}]}}}}",
            "]}}"
        ),
        price = price
    );
    let transported = MemoryTransport::new(&[("mix.json", panel.as_str())]);
    let outcome = run_with_transport(&arguments(&["workload-mix", "mix.json"]), &transported);
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.contains("underflow"));

    let template = json!({
        "model": "m",
        "provider": "p",
        "weights": {"all": 1},
        "pairs": [
            {
                "id": "a", "family": "a", "stratum": "all",
                "control": {
                    "verified": true,
                    "receipts": [{
                        "id": "ca", "provider": "p", "models": ["m"],
                        "prompt": 10, "output": 2, "cost": "__PRICE__"
                    }]
                },
                "variant": {
                    "verified": true,
                    "receipts": [{
                        "id": "va", "provider": "p", "models": ["m"],
                        "prompt": 10, "output": 2, "cost": 1
                    }]
                }
            },
            {
                "id": "b", "family": "b", "stratum": "all",
                "control": {
                    "verified": true,
                    "receipts": [{
                        "id": "cb", "provider": "p", "models": ["m"],
                        "prompt": 10, "output": 2, "cost": "__PRICE__"
                    }]
                },
                "variant": {
                    "verified": true,
                    "receipts": [{
                        "id": "vb", "provider": "p", "models": ["m"],
                        "prompt": 10, "output": 2, "cost": 1
                    }]
                }
            }
        ]
    });
    let text = serde_json::to_string(&template)?.replace("\"__PRICE__\"", "1.00000000000000001");
    let transported = MemoryTransport::new(&[("mix.json", text.as_str())]);
    let outcome = run_with_transport(&arguments(&["workload-mix", "mix.json"]), &transported);
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(
        parse_unique(&outcome.stdout)?
            .get("weighted_saving")
            .and_then(Value::as_f64),
        Some(1e-17)
    );

    let invalid_option = json!({
        "model": "m",
        "provider": "p",
        "weights": {"all": 1},
        "max_cache_delta_tokens": false,
        "pairs": cached_pairs(&digest('a'), (70, 20))
    });
    let text = serde_json::to_string(&invalid_option)?;
    let transported = MemoryTransport::new(&[("options.json", text.as_str())]);
    let outcome = run_with_transport(&arguments(&["workload-mix", "options.json"]), &transported);
    assert_eq!(outcome.exit_code, 2);
    assert!(outcome.stderr.contains("max_cache_delta_tokens"));

    let mut panel = json!({
        "model": "m",
        "provider": "p",
        "weights": {"all": 1},
        "require_matched_decisions": true,
        "max_cache_delta_tokens": 2,
        "pairs": cached_pairs(&digest('a'), (70, 20))
    });
    let text = serde_json::to_string(&panel)?;
    let transported = MemoryTransport::new(&[("options.json", text.as_str())]);
    let outcome = run_with_transport(&arguments(&["workload-mix", "options.json"]), &transported);
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(
        parse_unique(&outcome.stdout)?.get("cache_drift"),
        Some(&json!([]))
    );
    let Some(pair) = panel.get_mut("pairs").and_then(Value::as_array_mut) else {
        return Err("missing pairs".into());
    };
    if let Some(cache) = pair
        .first_mut()
        .and_then(|pair| pair.get_mut("variant"))
        .and_then(|arm| arm.get_mut("receipts"))
        .and_then(|rows| rows.get_mut(1))
        .and_then(|row| row.get_mut("cache"))
        .and_then(Value::as_object_mut)
    {
        cache.insert("cached_tokens".to_owned(), json!(80));
    }
    let text = serde_json::to_string(&panel)?;
    let transported = MemoryTransport::new(&[("options.json", text.as_str())]);
    let outcome = run_with_transport(&arguments(&["workload-mix", "options.json"]), &transported);
    assert_eq!(outcome.exit_code, 1);
    Ok(())
}

fn arguments(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}
