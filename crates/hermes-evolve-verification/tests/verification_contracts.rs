//! Integration contracts for the verification crate's deterministic instruments.

#![allow(clippy::unreadable_literal)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use hermes_evolve_verification::answer;
use hermes_evolve_verification::arxiv::{
    KINDS, MAX_ATOM_BYTES, Paper, grade, load_papers, papers_json, parse_atom, split_by_paper,
    task_id, tasks_for, validate_papers,
};
use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::decimal::{Decimal, MAX_DECIMAL_DIGITS, is_exact_decimal_or_int};
use hermes_evolve_verification::decision_ceiling;
use hermes_evolve_verification::decision_support;
use hermes_evolve_verification::economics::{self, GenerationBudgetInput, Objective};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::evidence_stop;
use hermes_evolve_verification::futility;
use hermes_evolve_verification::harness;
use hermes_evolve_verification::json::{self, canonical_string, parse_decimal, parse_unique};
use hermes_evolve_verification::order_equivalence;
use hermes_evolve_verification::order_selection;
use hermes_evolve_verification::pytest_evidence;
use hermes_evolve_verification::pytest_freshness;
use hermes_evolve_verification::ratchet;
use hermes_evolve_verification::repair_checkpoint;
use hermes_evolve_verification::repair_controller;
use hermes_evolve_verification::repair_edits;
use hermes_evolve_verification::repair_outcome;
use hermes_evolve_verification::repair_resources;
use hermes_evolve_verification::repair_sources::{self, SourceTarget};
use hermes_evolve_verification::scope_evidence;
use hermes_evolve_verification::selection_bounds;
use hermes_evolve_verification::selector_ceiling;
use hermes_evolve_verification::util;
use hermes_evolve_verification::workload_mix;
use hermes_evolve_verification::workload_preflight;
use hermes_evolve_verification::workload_reach;
use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Number, Value, json};
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn digest(byte: char) -> String {
    harness::sha256(format!("fixture-{byte}").as_bytes())
}

fn arguments(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn sample_papers(count: usize) -> Vec<Paper> {
    (0..count)
        .map(|index| {
            let month = index % 12 + 1;
            let month = if month < 10 {
                format!("0{month}")
            } else {
                month.to_string()
            };
            let suffix = format!("{:05}", index + 1);
            Paper {
                arxiv_id: format!("21{month}.{suffix}"),
                title: format!("Synthetic Verification Paper {suffix}"),
                first_author: format!("Author {}", index + 1),
                year: 2021,
            }
        })
        .collect()
}

fn atom_fixture() -> &'static str {
    r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2101.00001v2</id>
    <title>First   Synthetic Paper</title>
    <published>2021-01-08T00:00:00Z</published>
    <author><name>Alice Smith</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2102.00002</id>
    <title>Second Synthetic Paper</title>
    <published>2021-02-08T00:00:00Z</published>
    <author><name>Bob Jones</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2103.00003v1</id>
    <title>Third Synthetic Paper</title>
    <published>2021-03-08T00:00:00Z</published>
    <author><name>Carol White</name></author>
  </entry>
</feed>"#
}

fn response_arm(tasks: &[Value], artifact: &[u8], correct: bool) -> Value {
    let mut responses = serde_json::Map::new();
    for task in tasks {
        let id = task
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let answer = if correct {
            task.get("answer")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        } else {
            "unknown".to_owned()
        };
        responses.insert(id, Value::String(answer));
    }
    json!({
        "artifact_sha256": harness::sha256(artifact),
        "responses": Value::Object(responses),
    })
}

fn set_response(arm: &mut Value, id: &str, answer: &str) -> VResult<()> {
    let responses = arm
        .get_mut("responses")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| VerificationError::Integrity("missing responses".to_owned()))?;
    responses.insert(id.to_owned(), Value::String(answer.to_owned()));
    Ok(())
}

/// Build a response arm that only misses the answers of `wrong` papers.
fn response_arm_for_papers(tasks: &[Value], artifact: &[u8], wrong: &BTreeSet<&str>) -> Value {
    let mut responses = serde_json::Map::new();
    for task in tasks {
        let id = task
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let paper = task
            .get("paper")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let answer = if wrong.contains(paper) {
            "I am not sure.".to_owned()
        } else {
            task.get("answer")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        responses.insert(id, Value::String(answer));
    }
    json!({
        "artifact_sha256": harness::sha256(artifact),
        "responses": Value::Object(responses),
    })
}

type IntegrityRun = (Value, Value, Value, Value, Value);

/// Seal a hidden set with a fully wrong control and a fully right candidate.
fn integrity_run() -> Result<IntegrityRun, Box<dyn std::error::Error>> {
    let papers = sample_papers(22);
    let (manifest, sealed) = harness::seal(&papers, 11, 0.5, None, false)?;
    let frozen = harness::freeze(&manifest, b"control artifact", b"candidate artifact")?;
    let tasks = sealed
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| VerificationError::Integrity("missing tasks".to_owned()))?;
    let mut hidden: Vec<String> = tasks
        .iter()
        .filter_map(|task| task.get("paper").and_then(Value::as_str).map(str::to_owned))
        .collect();
    hidden.sort();
    hidden.dedup();
    let wrong: BTreeSet<&str> = hidden.iter().map(String::as_str).collect();
    let control = response_arm_for_papers(tasks, b"control artifact", &wrong);
    let candidate = response_arm_for_papers(tasks, b"candidate artifact", &BTreeSet::new());
    Ok((manifest, sealed, frozen, control, candidate))
}

/// Evaluate a corrupted run and return the failure it must raise.
fn evaluate_error(
    manifest: &Value,
    sealed: &Value,
    frozen: &Value,
    control: &[u8],
    candidate: &[u8],
    control_responses: &Value,
    candidate_responses: &Value,
) -> Result<VerificationError, Box<dyn std::error::Error>> {
    Ok(harness::evaluate(
        manifest,
        sealed,
        frozen,
        control,
        candidate,
        control_responses,
        candidate_responses,
    )
    .err()
    .ok_or("evaluation unexpectedly succeeded")?)
}

fn report(digest_byte: char, order: &[&str], failed: &[&str]) -> Value {
    let mut nodes = serde_json::Map::new();
    for node in ["a", "b", "c"] {
        let outcome = if failed.contains(&node) {
            "failed"
        } else {
            "passed"
        };
        nodes.insert(node.to_owned(), json!([["call", outcome]]));
    }
    let mut sites_map = serde_json::Map::new();
    for node in failed {
        sites_map.insert((*node).to_owned(), Value::String(digest('d')));
    }
    json!({
        "source_unchanged": true,
        "source_sha256": digest(digest_byte),
        "exit": i32::from(!failed.is_empty()),
        "nodes": Value::Object(nodes),
        "covered": ["a", "b", "c"],
        "failed": failed,
        "execution_order": order,
        "failure_sites": Value::Object(sites_map),
    })
}

#[test]
fn strict_json_decimal_and_serialization_contracts() -> TestResult {
    assert!(parse_unique(r#"{"a":1,"a":2}"#).is_err());
    assert!(parse_unique(r#"{"a":NaN}"#).is_err());
    assert!(parse_unique(r#"{"a":1e999}"#).is_err());
    assert_eq!(
        parse_unique(r#"{"a":[1,true,null]}"#)?,
        json!({"a": [1, true, null]})
    );
    let decimal = parse_decimal("1.20")?;
    let rational = Decimal::from_value(&decimal)
        .and_then(|value| value.to_rational())
        .ok_or(VerificationError::Value("missing decimal".to_owned()))?;
    assert_eq!(rational, BigRational::new(BigInt::from(6), BigInt::from(5)));
    assert_eq!(Decimal::parse("1.0"), Decimal::parse("1"));
    assert_eq!(
        Decimal::parse("12.30").map(|value| value.adjusted()),
        Some(1)
    );
    assert_eq!(Decimal::parse("1e"), None);
    assert_eq!(json::repr_f64(1e16), "1e+16");
    assert_eq!(json::repr_f64(1e-5), "1e-05");
    assert_eq!(json::repr_f64(0.1), "0.1");
    let value = json!({"b": [1, 2], "a": {"é": "x"}});
    assert_eq!(
        canonical_string(&value)?,
        r#"{"a":{"\u00e9":"x"},"b":[1,2]}"#
    );
    let pretty = json::dumps_pretty(&value)?;
    assert!(pretty.starts_with("{\n  \"a\": {\n    \"\\u00e9\": \"x\"\n  },\n  \"b\": [\n"));
    assert!(pretty.ends_with("]\n}\n"));
    let oversized_digits = format!("1{}", "0".repeat(MAX_DECIMAL_DIGITS));
    assert!(Decimal::parse(&oversized_digits).is_none());
    assert!(Decimal::parse("1e2001").is_none());
    assert!(Decimal::parse("1e-2001").is_none());
    assert!(Decimal::parse("1e2000").is_some());
    let mut allowed_depth = json!(0);
    for _ in 0..json::MAX_JSON_DEPTH {
        allowed_depth = Value::Array(vec![allowed_depth]);
    }
    assert!(canonical_string(&allowed_depth).is_ok());
    assert!(json::dumps_default(&allowed_depth).is_ok());
    assert!(json::dumps_pretty(&allowed_depth).is_ok());
    let mut too_deep = json!(0);
    for _ in 0..=json::MAX_JSON_DEPTH {
        too_deep = Value::Array(vec![too_deep]);
    }
    assert!(canonical_string(&too_deep).is_err());
    assert!(json::dumps_default(&too_deep).is_err());
    assert!(json::dumps_pretty(&too_deep).is_err());
    let deep_json = format!(
        "{}0{}",
        "[".repeat(json::MAX_JSON_DEPTH + 1),
        "]".repeat(json::MAX_JSON_DEPTH + 1)
    );
    assert!(parse_unique(&deep_json).is_err());
    Ok(())
}

#[test]
fn reserved_decimal_marker_cannot_be_forged() -> TestResult {
    // A decimal the parser preserved keeps every digit.
    let decimal = parse_decimal("1.00000000000000001")?;
    let exact = Decimal::from_value(&decimal)
        .and_then(|value| value.to_rational())
        .ok_or(VerificationError::Value("missing exact decimal".to_owned()))?;
    assert_eq!(
        exact,
        BigRational::new(
            BigInt::parse_bytes(b"100000000000000001", 10)
                .ok_or(VerificationError::Value("invalid numerator".to_owned()))?,
            BigInt::from(100_000_000_000_000_000_u64),
        )
    );

    // Source text is refused for carrying the marker key, whichever parser
    // reads it, wherever the key sits and whatever the entry holds.
    for document in [
        r#"{"__hermes_evolve_decimal__":"0.03"}"#,
        r#"{"__hermes_evolve_decimal__":"1"}"#,
        r#"{"__hermes_evolve_decimal__":7}"#,
        r#"{"__hermes_evolve_decimal__":null}"#,
        r#"{"a":1,"__hermes_evolve_decimal__":"0.03"}"#,
        r#"{"a":{"__hermes_evolve_decimal__":"0.03"}}"#,
        r#"[{"__hermes_evolve_decimal__":"0.03"}]"#,
    ] {
        for parsed in [parse_unique(document), parse_decimal(document)] {
            assert!(
                matches!(
                    parsed,
                    Err(VerificationError::Value(ref message))
                        if message == "reserved decimal marker key"
                ),
                "{document}"
            );
        }
    }

    // A marker built by hand is a number only in the shape the parser
    // stores, and then it denotes exactly the decimal its lexeme shows.
    for lexeme in ["7.5", "-0.03", "1e-9", "18446744073709551616"] {
        let marker = json!({"__hermes_evolve_decimal__": lexeme});
        assert!(is_exact_decimal_or_int(&marker), "{lexeme}");
        assert!(Decimal::from_value(&marker).is_some(), "{lexeme}");
    }
    assert_eq!(
        Decimal::from_value(&json!({"__hermes_evolve_decimal__": "7.5"})),
        Decimal::from_value(&parse_decimal("7.5")?)
    );
    for lexeme in [
        "7", "-3", "+7.5", " 7.5", "7.5 ", "007", ".5", "7.", "1e", "0x10", "1_000", "NaN", "",
    ] {
        let marker = json!({"__hermes_evolve_decimal__": lexeme});
        assert!(!is_exact_decimal_or_int(&marker), "{lexeme}");
        assert!(Decimal::from_value(&marker).is_none(), "{lexeme}");
    }
    for other in [
        json!({"__hermes_evolve_decimal__": 7.5}),
        json!({"__hermes_evolve_decimal__": "7.5", "other": 1}),
        json!({}),
        json!("7.5"),
    ] {
        assert!(!is_exact_decimal_or_int(&other));
        assert!(Decimal::from_value(&other).is_none());
    }

    // A binary float is never exact, an integer always is.
    assert!(!is_exact_decimal_or_int(&json!(7.5)));
    assert!(!is_exact_decimal_or_int(&json!(7.0)));
    assert!(!is_exact_decimal_or_int(&parse_unique("7.5")?));
    assert!(Decimal::from_exact_value(&json!(7.5)).is_none());
    for integer in [json!(7), parse_unique("7")?, parse_decimal("7")?] {
        assert!(is_exact_decimal_or_int(&integer));
    }
    assert!(is_exact_decimal_or_int(&parse_decimal("7.5")?));
    Ok(())
}

#[test]
fn arxiv_parse_split_and_grading_contracts() -> TestResult {
    let papers = parse_atom(atom_fixture().as_bytes())?;
    assert_eq!(papers.len(), 3);
    assert_eq!(papers[0].arxiv_id, "2101.00001");
    assert_eq!(papers[0].title, "First Synthetic Paper");
    assert_eq!(papers[0].first_author, "Alice Smith");
    assert!(parse_atom(b"<!DOCTYPE feed [<!ENTITY x \"y\">]><feed/>").is_err());
    let mut oversized_atom = atom_fixture().as_bytes().to_vec();
    oversized_atom.resize(MAX_ATOM_BYTES + 1, b' ');
    assert!(parse_atom(&oversized_atom).is_err());
    let duplicate_attr = atom_fixture().replace("<feed xmlns=", "<feed x=\"1\" x=\"2\" xmlns=");
    assert!(parse_atom(duplicate_attr.as_bytes()).is_err());
    let mut extra_attrs = String::new();
    for index in 0..1_000 {
        write!(&mut extra_attrs, " a{index}=\"v\"")?;
    }
    let many_attrs = atom_fixture().replace("<feed xmlns=", &format!("<feed{extra_attrs} xmlns="));
    assert!(parse_atom(many_attrs.as_bytes()).is_err());
    let mut nested_ns = String::new();
    for level in 0..10 {
        nested_ns.push_str("<wrap");
        for index in 0..10 {
            write!(&mut nested_ns, " xmlns:p{level}_{index}=\"urn:x\"")?;
        }
        nested_ns.push('>');
    }
    for _ in 0..10 {
        nested_ns.push_str("</wrap>");
    }
    let many_namespaces = atom_fixture().replace("  <entry>", &format!("{nested_ns}  <entry>"));
    assert!(parse_atom(many_namespaces.as_bytes()).is_err());
    let bad_year = atom_fixture().replace("<published>2021-01-08", "<published>2019-01-08");
    assert!(parse_atom(bad_year.as_bytes()).is_err());
    let tasks = tasks_for(&papers);
    assert_eq!(tasks.len(), papers.len() * KINDS.len());
    let id_task = tasks
        .iter()
        .find(|task| {
            task.get("paper").and_then(Value::as_str) == Some("2102.00002")
                && task.get("kind").and_then(Value::as_str) == Some("arxiv-id")
        })
        .cloned()
        .ok_or(VerificationError::Integrity("missing task".to_owned()))?;
    assert_eq!(grade(&id_task, "See arXiv:2102.00002v3.", &papers)?.0, 1.0);
    assert_eq!(
        grade(&id_task, "See 2102.00002.5 for details.", &papers)?.0,
        0.0
    );
    assert_eq!(
        grade(&id_task, "Maybe 2102.00002 or 2102.00003.", &papers)?.0,
        0.0
    );
    let year_task = tasks
        .iter()
        .find(|task| {
            task.get("paper").and_then(Value::as_str) == Some("2102.00002")
                && task.get("kind").and_then(Value::as_str) == Some("year")
        })
        .cloned()
        .ok_or(VerificationError::Integrity("missing task".to_owned()))?;
    assert_eq!(
        grade(&year_task, "2102.00002 was submitted in 2021.", &papers)?.0,
        1.0
    );
    let title_task = tasks
        .iter()
        .find(|task| {
            task.get("paper").and_then(Value::as_str) == Some("2101.00001")
                && task.get("kind").and_then(Value::as_str) == Some("title")
        })
        .cloned()
        .ok_or(VerificationError::Integrity("missing task".to_owned()))?;
    assert_eq!(grade(&title_task, "FirstSyntheticPaper", &papers)?.0, 1.0);
    let authors = vec![
        Paper {
            first_author: "王 小明".to_owned(),
            ..papers[0].clone()
        },
        Paper {
            first_author: "王 小华".to_owned(),
            ..papers[1].clone()
        },
        Paper {
            first_author: "José García".to_owned(),
            ..papers[2].clone()
        },
    ];
    let author_tasks = tasks_for(&authors);
    let first_author = author_tasks
        .iter()
        .find(|task| {
            task.get("paper").and_then(Value::as_str) == Some("2101.00001")
                && task.get("kind").and_then(Value::as_str) == Some("first-author")
        })
        .cloned()
        .ok_or(VerificationError::Integrity("missing task".to_owned()))?;
    assert_eq!(grade(&first_author, "王 小华", &authors)?.0, 0.0);
    assert_eq!(grade(&first_author, "王 小明", &authors)?.0, 1.0);
    let spanish = author_tasks
        .iter()
        .find(|task| {
            task.get("paper").and_then(Value::as_str) == Some("2103.00003")
                && task.get("kind").and_then(Value::as_str) == Some("first-author")
        })
        .cloned()
        .ok_or(VerificationError::Integrity("missing task".to_owned()))?;
    assert_eq!(grade(&spanish, "Jose Garcia", &authors)?.0, 1.0);
    let split = split_by_paper(&papers, 7, 1.0 / 3.0, 0.2)?;
    let ids: BTreeSet<String> = split
        .hidden
        .iter()
        .chain(&split.val)
        .chain(&split.train)
        .map(|paper| paper.arxiv_id.clone())
        .collect();
    assert_eq!(ids.len(), papers.len());
    assert_eq!(
        split_by_paper(&papers, 7, 1.0 / 3.0, 0.2)?.train,
        split.train
    );
    let mut bad = sample_papers(3);
    bad[0].title = "---".to_owned();
    assert!(validate_papers(bad).is_err());
    assert_eq!(
        task_id("2101.00001", "title"),
        task_id("2101.00001", "title")
    );
    Ok(())
}

#[test]
fn harness_seal_evaluate_replay_contract() -> TestResult {
    let papers = sample_papers(12);
    let salt = "00".repeat(32);
    let (manifest, sealed) = harness::seal(&papers, 11, 0.5, Some(&salt), false)?;
    assert_eq!(
        manifest.get("schema").and_then(Value::as_str),
        Some(harness::SCHEMA)
    );
    let questions = harness::hidden_questions(&manifest, &sealed)?;
    assert_ne!(questions, [] as [serde_json::Value; 0]);
    for question in &questions {
        assert!(question.get("answer").is_none());
        assert!(question.get("question").is_some());
    }
    let control = b"control artifact";
    let candidate = b"candidate artifact";
    let frozen = harness::freeze(&manifest, control, candidate)?;
    let hidden = sealed
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or(VerificationError::Integrity("missing hidden".to_owned()))?;
    let control_responses = response_arm(hidden, control, false);
    let candidate_responses = response_arm(hidden, candidate, true);
    let verdict = harness::evaluate(
        &manifest,
        &sealed,
        &frozen,
        control,
        candidate,
        &control_responses,
        &candidate_responses,
    )?;
    assert_eq!(
        verdict.get("decision").and_then(Value::as_str),
        Some("accept")
    );
    assert_eq!(
        verdict
            .get("candidate_feedback")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(0)
    );
    assert_eq!(
        verdict.get("primary_tasks").and_then(Value::as_i64),
        Some(18)
    );
    let again = harness::replay(
        &verdict,
        &manifest,
        &sealed,
        &frozen,
        control,
        candidate,
        &control_responses,
        &candidate_responses,
    )?;
    assert_eq!(canonical_string(&again)?, canonical_string(&verdict)?);
    let mut tampered = verdict.clone();
    if let Some(object) = tampered.as_object_mut() {
        object.insert("decision".to_owned(), Value::String("reject".to_owned()));
    }
    assert!(
        harness::replay(
            &tampered,
            &manifest,
            &sealed,
            &frozen,
            control,
            candidate,
            &control_responses,
            &candidate_responses,
        )
        .is_err()
    );
    let policy = harness::PinnedPolicy {
        alpha: 0.1,
        ..harness::PinnedPolicy::default()
    };
    assert!(
        harness::evaluate_with_policy(
            &manifest,
            &sealed,
            &frozen,
            control,
            candidate,
            &control_responses,
            &candidate_responses,
            &policy,
        )
        .is_err()
    );
    let hidden_papers = sample_papers(1);
    assert!(harness::scan_leaks(&hidden_papers[0].arxiv_id, &hidden_papers, "text").is_err());
    Ok(())
}

#[test]
fn primary_gain_boundaries() -> TestResult {
    let cases = [
        (39_usize, 6_usize, "accept"),
        (40, 6, "accept"),
        (41, 6, "reject"),
        (20, 4, "reject"),
        (20, 5, "accept"),
    ];
    for (count, wins, decision) in cases {
        for other_answers_correct in [false, true] {
            let papers = sample_papers(2 * count);
            let (manifest, sealed) = harness::seal(&papers, 11, 0.5, None, false)?;
            let tasks = sealed
                .get("tasks")
                .and_then(Value::as_array)
                .ok_or_else(|| VerificationError::Integrity("missing tasks".to_owned()))?;
            let mut hidden_papers: Vec<String> = tasks
                .iter()
                .filter_map(|task| task.get("paper").and_then(Value::as_str).map(str::to_owned))
                .collect();
            hidden_papers.sort();
            hidden_papers.dedup();
            assert_eq!(hidden_papers.len(), count);
            let win_papers: BTreeSet<&str> = hidden_papers
                .iter()
                .take(wins)
                .map(String::as_str)
                .collect();
            let control_artifact = b"control artifact";
            let candidate_artifact = b"candidate artifact";
            let mut control = response_arm(tasks, control_artifact, other_answers_correct);
            let mut candidate = response_arm(tasks, candidate_artifact, other_answers_correct);
            for task in tasks {
                if task.get("kind").and_then(Value::as_str) != Some("title") {
                    continue;
                }
                let Some(paper) = task.get("paper").and_then(Value::as_str) else {
                    continue;
                };
                if !win_papers.contains(paper) {
                    continue;
                }
                let id = task
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| VerificationError::Integrity("missing task id".to_owned()))?;
                let answer = task.get("answer").and_then(Value::as_str).ok_or_else(|| {
                    VerificationError::Integrity("missing task answer".to_owned())
                })?;
                set_response(&mut control, id, "I am not sure.")?;
                set_response(&mut candidate, id, answer)?;
            }
            let frozen = harness::freeze(&manifest, control_artifact, candidate_artifact)?;
            let verdict = harness::evaluate(
                &manifest,
                &sealed,
                &frozen,
                control_artifact,
                candidate_artifact,
                &control,
                &candidate,
            )?;
            let exponent = i32::try_from(wins)?;
            assert_eq!(verdict["p_value"].as_f64(), Some(2f64.powi(-exponent)));
            assert_eq!(verdict["decision"].as_str(), Some(decision));
            let expected_delta =
                f64::from(u32::try_from(wins)?) / f64::from(u32::try_from(3 * count)?);
            assert_eq!(verdict["delta"].as_f64(), Some(expected_delta));
        }
    }
    Ok(())
}

#[test]
fn primary_means_round_once_at_half_even_boundary() -> TestResult {
    // 21 exact title hits over 384 primary tasks is 0.0546875, a half-even tie
    // at six decimals; accumulating per-paper thirds puts the mean just below.
    let papers: Vec<Paper> = (1..=256)
        .map(|index| Paper {
            arxiv_id: format!("2301.{index:05}"),
            title: format!("Offline fixture number {index:03} end"),
            first_author: format!("Test Author{index:03}"),
            year: 2023,
        })
        .collect();
    let (manifest, sealed) = harness::seal(&papers, 11, 0.5, None, false)?;
    let tasks = sealed
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| VerificationError::Integrity("missing tasks".to_owned()))?;
    let mut hidden_papers: Vec<String> = tasks
        .iter()
        .filter_map(|task| task.get("paper").and_then(Value::as_str).map(str::to_owned))
        .collect();
    hidden_papers.sort();
    hidden_papers.dedup();
    let first_hidden: BTreeSet<&str> = hidden_papers.iter().take(21).map(String::as_str).collect();
    let control_artifact = b"control artifact";
    let candidate_artifact = b"candidate artifact";
    let mut control = response_arm(tasks, control_artifact, false);
    let mut candidate = response_arm(tasks, candidate_artifact, false);
    for task in tasks {
        if task.get("kind").and_then(Value::as_str) != Some("title") {
            continue;
        }
        let Some(paper) = task.get("paper").and_then(Value::as_str) else {
            continue;
        };
        if !first_hidden.contains(paper) {
            continue;
        }
        let id = task
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("missing task id".to_owned()))?;
        let answer = task
            .get("answer")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("missing task answer".to_owned()))?;
        set_response(&mut control, id, answer)?;
        set_response(&mut candidate, id, answer)?;
    }
    let frozen = harness::freeze(&manifest, control_artifact, candidate_artifact)?;
    let verdict = harness::evaluate(
        &manifest,
        &sealed,
        &frozen,
        control_artifact,
        candidate_artifact,
        &control,
        &candidate,
    )?;
    assert_eq!(verdict["control_mean"].as_f64(), Some(0.054688));
    assert_eq!(verdict["candidate_mean"].as_f64(), Some(0.054688));
    Ok(())
}

#[test]
fn one_regressed_paper_rejects_an_otherwise_significant_gain() -> TestResult {
    let papers = sample_papers(22);
    let (manifest, sealed) = harness::seal(&papers, 11, 0.5, None, false)?;
    let tasks = sealed
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| VerificationError::Integrity("missing tasks".to_owned()))?;
    let mut hidden: Vec<String> = tasks
        .iter()
        .filter_map(|task| task.get("paper").and_then(Value::as_str).map(str::to_owned))
        .collect();
    hidden.sort();
    hidden.dedup();
    // The candidate regresses one hidden paper while improving every other.
    let control_wrong: BTreeSet<&str> = hidden[1..].iter().map(String::as_str).collect();
    let candidate_wrong: BTreeSet<&str> = [hidden[0].as_str()].into_iter().collect();
    let control = response_arm_for_papers(tasks, b"control artifact", &control_wrong);
    let candidate = response_arm_for_papers(tasks, b"candidate artifact", &candidate_wrong);
    let frozen = harness::freeze(&manifest, b"control artifact", b"candidate artifact")?;
    let verdict = harness::evaluate(
        &manifest,
        &sealed,
        &frozen,
        b"control artifact",
        b"candidate artifact",
        &control,
        &candidate,
    )?;
    assert!(
        verdict["p_value"]
            .as_f64()
            .is_some_and(|value| value < 0.05)
    );
    assert!(verdict["delta"].as_f64().is_some_and(|value| value >= 0.05));
    assert_eq!(verdict["regressed_papers"].as_i64(), Some(1));
    assert_eq!(verdict["decision"].as_str(), Some("reject"));
    Ok(())
}

#[test]
fn unchecked_integrity_paths_fail_closed() -> TestResult {
    // A tampered control digest inside the freeze record.
    let (manifest, sealed, mut frozen, control, candidate) = integrity_run()?;
    if let Some(object) = frozen.as_object_mut() {
        object.insert("control_sha256".to_owned(), Value::String("0".repeat(64)));
    }
    let error = evaluate_error(
        &manifest,
        &sealed,
        &frozen,
        b"control artifact",
        b"candidate artifact",
        &control,
        &candidate,
    )?;
    assert!(error.to_string().contains("control_sha256"));

    // Hidden answers leaked into the control artifact.
    let (manifest, sealed, _frozen, mut control, candidate) = integrity_run()?;
    let blob: Vec<u8> = sealed
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| VerificationError::Integrity("missing tasks".to_owned()))?
        .iter()
        .filter_map(|task| task.get("answer").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n")
        .into_bytes();
    let frozen = harness::freeze(&manifest, &blob, b"candidate artifact")?;
    if let Some(object) = control.as_object_mut() {
        object.insert(
            "artifact_sha256".to_owned(),
            Value::String(harness::sha256(&blob)),
        );
    }
    let error = evaluate_error(
        &manifest,
        &sealed,
        &frozen,
        &blob,
        b"candidate artifact",
        &control,
        &candidate,
    )?;
    assert!(error.to_string().contains("leaked into control"));

    // A candidate response beyond the length cap.
    let (manifest, sealed, frozen, control, mut candidate) = integrity_run()?;
    {
        let responses = candidate
            .get_mut("responses")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| VerificationError::Integrity("missing responses".to_owned()))?;
        let first = responses
            .keys()
            .next()
            .cloned()
            .ok_or("empty candidate responses")?;
        responses.insert(
            first,
            Value::String("x".repeat(harness::MAX_RESPONSE_CHARS + 1)),
        );
    }
    let error = evaluate_error(
        &manifest,
        &sealed,
        &frozen,
        b"control artifact",
        b"candidate artifact",
        &control,
        &candidate,
    )?;
    assert!(error.to_string().contains("too long"));

    // A grader digest that no longer matches the sealed set.
    let (mut manifest, mut sealed, _frozen, control, candidate) = integrity_run()?;
    if let Some(object) = manifest.as_object_mut() {
        object.insert("grader_sha256".to_owned(), Value::String("0".repeat(64)));
    }
    if let Some(object) = sealed.as_object_mut() {
        let digest = harness::sha256(canonical_string(&manifest)?.as_bytes());
        object.insert("manifest_sha256".to_owned(), Value::String(digest));
    }
    let frozen = harness::freeze(&manifest, b"control artifact", b"candidate artifact")?;
    let error = evaluate_error(
        &manifest,
        &sealed,
        &frozen,
        b"control artifact",
        b"candidate artifact",
        &control,
        &candidate,
    )?;
    assert!(error.to_string().contains("grader changed"));
    Ok(())
}

#[test]
fn response_at_length_cap_is_scored() -> TestResult {
    let (manifest, sealed, frozen, control, mut candidate) = integrity_run()?;
    let tasks = sealed
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| VerificationError::Integrity("missing tasks".to_owned()))?;
    let title_task = tasks
        .iter()
        .find(|task| task.get("kind").and_then(Value::as_str) == Some("title"))
        .ok_or("missing title task")?;
    let id = title_task
        .get("id")
        .and_then(Value::as_str)
        .ok_or("missing task id")?;
    set_response(&mut candidate, id, &"x".repeat(harness::MAX_RESPONSE_CHARS))?;
    let verdict = harness::evaluate(
        &manifest,
        &sealed,
        &frozen,
        b"control artifact",
        b"candidate artifact",
        &control,
        &candidate,
    )?;
    let feedback = verdict
        .get("candidate_feedback")
        .and_then(Value::as_array)
        .ok_or("missing candidate feedback")?;
    assert!(
        feedback
            .iter()
            .any(|row| row.get("task").and_then(Value::as_str) == Some(id))
    );
    Ok(())
}

#[test]
fn answer_economics_and_ratchet_contracts() -> TestResult {
    let gold = json!({"name": "Ada", "count": 2, "ok": true});
    assert_eq!(answer::grade_record(None, &gold)?, "missing");
    assert_eq!(answer::grade_record(Some("   "), &gold)?, "missing");
    assert_eq!(answer::grade_record(Some("not json"), &gold)?, "invalid");
    assert_eq!(answer::grade_record(Some("[1]"), &gold)?, "not_object");
    assert_eq!(
        answer::grade_record(Some(r#"{"name":"Ada","count":2}"#), &gold)?,
        "wrong_fields"
    );
    assert_eq!(
        answer::grade_record(Some(r#"{"name":"Ada","count":"2","ok":true}"#), &gold)?,
        "wrong_type"
    );
    assert_eq!(
        answer::grade_record(Some(r#"{"name":"Ada","count":2,"ok":true}"#), &gold)?,
        "exact"
    );
    assert_eq!(
        answer::grade_record(
            Some("```json\n{\"name\":\"Ada\",\"count\":2,\"ok\":false}\n```"),
            &gold
        )?,
        "wrapped_wrong"
    );
    let attempts = json!({
        "a": [{"models": ["m"], "prompt": 10, "output": 5, "cost": 0.25, "provider": "p"}]
    });
    let verified = vec!["a".to_owned()];
    let summary = economics::summarize("m", &attempts, &verified)?;
    assert_eq!(summary.attempts, 1);
    assert_eq!(summary.verified, 1);
    assert_eq!(summary.cost, 0.25);
    let projection = economics::generation_budget(&GenerationBudgetInput {
        model: "m",
        provider: "p",
        attempts: &attempts,
        verified: &verified,
        objective: Objective::Efficiency,
        uses: 10,
        saving_fraction: Number::from(1),
        generation_cost: Number::from(0),
        per_use_cost: Number::from(0),
    })?;
    assert_eq!(projection.decision, "feasible");
    assert_eq!(projection.minimum_uses, Some(1));
    let plan = json!({
        "suite": "suite-a",
        "baseline": "v1",
        "required": ["x"],
        "checks": {"x": false, "y": true}
    });
    let plan_bytes = serde_json::to_vec(&plan)?;
    let commitment = harness::sha256(&plan_bytes);
    let evidence = json!({
        "candidate": "v2",
        "commitment": commitment,
        "checks": {"x": true, "y": true}
    });
    let evidence_bytes = serde_json::to_vec(&evidence)?;
    let result = ratchet::compare(&plan_bytes, &evidence_bytes, &commitment)?;
    assert_eq!(result.get("improved").and_then(Value::as_bool), Some(true));
    assert_eq!(result.get("gained"), Some(&json!(["x"])));
    assert!(ratchet::compare(&plan_bytes, &evidence_bytes, &digest('0')).is_err());
    Ok(())
}

#[test]
fn futility_decimal_and_all_routes_contracts() -> TestResult {
    let control = json!({"a": {"verified": true, "receipts": [
        {"id": "r1", "provider": "p", "models": ["m"], "prompt": 40, "output": 7, "cost": 10}
    ]}});
    let met = json!({"a": {"verified": true, "receipts": [
        {"id": "r2", "provider": "p", "models": ["m"], "prompt": 40, "output": 7, "cost": 8}
    ]}});
    let result = futility::screen("m", "p", &control, &met, 20)?;
    assert_eq!(result.get("decision").and_then(Value::as_str), Some("met"));
    let expensive = json!({"a": {"verified": true, "receipts": [
        {"id": "r2", "provider": "p", "models": ["m"], "prompt": 40, "output": 7, "cost": 9}
    ]}});
    let stopped = futility::screen("m", "p", &control, &expensive, 20)?;
    assert_eq!(
        stopped.get("decision").and_then(Value::as_str),
        Some("stop_cost")
    );
    let decimal_panel = parse_decimal(
        r#"{"a":{"verified":true,"receipts":[
            {"id":"r3","provider":"p","models":["m"],"prompt":40,"output":7,"cost":7.5}
        ]}}"#,
    )?;
    let decimal_result = futility::screen("m", "p", &control, &decimal_panel, 20)?;
    assert_eq!(
        decimal_result.get("decision").and_then(Value::as_str),
        Some("met")
    );
    assert!(
        futility::screen(
            "m",
            "p",
            &control,
            &json!({"a": {"verified": true, "receipts": [
                {"id": "r4", "provider": "p", "models": ["m"], "prompt": 40, "output": 7, "cost": 7.5}
            ]}}),
            20
        )
        .is_err()
    );
    let plan = json!({
        "provider": "p",
        "models": ["m", "n"],
        "tasks": ["t1"],
        "min_saving_pct": 20
    });
    let commitment = digest('c');
    let observed = json!({
        "m": {"control": {"t1": {"verified": true, "receipts": [
            {"id": "m1", "provider": "p", "models": ["m"], "prompt": 40, "output": 7, "cost": 10}
        ]}}, "candidate": {"t1": {"verified": true, "receipts": [
            {"id": "m2", "provider": "p", "models": ["m"], "prompt": 40, "output": 7, "cost": 8}
        ]}}},
        "n": {"control": {"t1": {"verified": true, "receipts": [
            {"id": "n1", "provider": "p", "models": ["n"], "prompt": 40, "output": 7, "cost": 10}
        ]}}, "candidate": {"t1": {"verified": true, "receipts": [
            {"id": "n2", "provider": "p", "models": ["n"], "prompt": 40, "output": 7, "cost": 9}
        ]}}}
    });
    let evidence = json!({"commitment": commitment, "observed": observed});
    let routes = futility::all_routes(&plan, &evidence, &commitment)?;
    assert_eq!(
        routes.get("decision").and_then(Value::as_str),
        Some("stop_joint")
    );
    Ok(())
}

#[test]
fn evidence_stop_report_frontier_and_probe_contracts() -> TestResult {
    let attempts = json!({
        "a": [
            {"id": "1", "models": ["m"], "provider": "p", "prompt": 50, "output": 10,
             "cost": 0.01, "cache": {"cached_tokens": 15, "cache_write_tokens": 20},
             "kind": "batch", "evidence": true, "calls": 3},
            {"id": "2", "models": ["m"], "provider": "p", "prompt": 50, "output": 10,
             "cost": 0.01, "cache": {"cached_tokens": 15, "cache_write_tokens": 20},
             "kind": "verified", "evidence": false, "calls": 0}
        ],
        "b": [
            {"id": "3", "models": ["m"], "provider": "p", "prompt": 50, "output": 10,
             "cost": 0.01, "cache": {"cached_tokens": 15, "cache_write_tokens": 20},
             "kind": "pending", "evidence": false, "calls": 0}
        ]
    });
    let report = evidence_stop::report("m", "p", &attempts, None)?;
    assert_eq!(report.get("verified").and_then(Value::as_u64), Some(1));
    assert_eq!(report.get("calls").and_then(Value::as_u64), Some(3));
    assert_eq!(
        report
            .get("terminal")
            .and_then(|value| value.get("verified"))
            .and_then(Value::as_u64),
        Some(1)
    );
    let capped = evidence_stop::report("m", "p", &attempts, Some(1))?;
    assert_eq!(capped.get("request_cap").and_then(Value::as_u64), Some(1));
    let receipt = evidence_stop::probe_receipt("r", "s", "check", b"contract", b"fixture", true);
    assert_eq!(receipt.get("passed").and_then(Value::as_bool), Some(true));
    let control = json!({
        "a": [
            {"id": "x", "models": ["m"], "provider": "p", "prompt": 50, "output": 10,
             "cost": 0.1, "cache": {"cached_tokens": 15, "cache_write_tokens": 20},
             "kind": "batch", "evidence": true, "calls": 1},
            {"id": "y", "models": ["m"], "provider": "p", "prompt": 50, "output": 10,
             "cost": 0.2, "cache": {"cached_tokens": 15, "cache_write_tokens": 20},
             "kind": "pending", "evidence": false, "calls": 0}
        ]
    });
    let candidate = json!({
        "a": [
            {"id": "x", "models": ["m"], "provider": "p", "prompt": 50, "output": 10,
             "cost": 0.1, "cache": {"cached_tokens": 15, "cache_write_tokens": 20},
             "kind": "batch", "evidence": true, "calls": 1},
            {"id": "z", "models": ["m"], "provider": "p", "prompt": 50, "output": 10,
             "cost": 0.1, "cache": {"cached_tokens": 15, "cache_write_tokens": 20},
             "kind": "verified", "evidence": false, "calls": 0}
        ]
    });
    let frontier = evidence_stop::frontier("m", "p", &control, &candidate)?;
    assert_eq!(frontier.get("hold").and_then(Value::as_bool), Some(false));
    assert!(evidence_stop::frontier("m", "p", &control, &json!({"a": []})).is_err());
    Ok(())
}

#[test]
fn pytest_evidence_and_freshness_contracts() -> TestResult {
    let frames = vec![(Some("mod".to_owned()), "call".to_owned(), 12_u64)];
    let site = pytest_evidence::failure_site("builtins", "AssertionError", &frames)
        .ok_or(VerificationError::Value("missing site".to_owned()))?;
    assert_eq!(
        site,
        pytest_evidence::failure_site("builtins", "AssertionError", &frames)
            .ok_or(VerificationError::Value("missing site".to_owned()))?
    );
    assert!(json::is_sha256(&Value::String(site.clone())));
    let mut files = BTreeMap::new();
    files.insert("a.txt".to_owned(), b"one".to_vec());
    files.insert("b.txt".to_owned(), b"two".to_vec());
    let inputs = pytest_evidence::inputs_digest(&files);
    assert!(json::is_sha256(&Value::String(inputs)));
    let plugins = pytest_evidence::plugin_set(
        &[
            ("zeta".to_owned(), None),
            ("alpha".to_owned(), Some(digest('a'))),
        ],
        &[("plug".to_owned(), "1.0".to_owned())],
    );
    assert_eq!(
        plugins
            .get(0)
            .and_then(|rows| rows.as_array())
            .and_then(|rows| rows.first())
            .and_then(|row| row.get(0))
            .and_then(Value::as_str),
        Some("alpha")
    );
    let fingerprint = pytest_evidence::environment_read_fingerprint("KEY", Some("value"))?;
    assert!(json::is_sha256(&Value::String(fingerprint.0)));
    assert_eq!(
        pytest_evidence::local_import_key("mod", "mod.py")?,
        r#"["mod", "mod.py"]"#
    );
    let runtime = json!({
        "implementation": "cpython", "python": "3.14", "platform": "linux",
        "machine": "x86_64", "pytest": "9"
    });
    let node = "test_a.py::test_one";
    let mut test_files_map = serde_json::Map::new();
    test_files_map.insert(node.to_owned(), Value::String(digest('d')));
    let test_files = Value::Object(test_files_map);
    let mut report_nodes = serde_json::Map::new();
    report_nodes.insert(node.to_owned(), json!([["call", "passed"]]));
    let report = json!({
        "collect_only": false,
        "source_unchanged": true,
        "source_sha256": digest('s'),
        "source_path_sha256": digest('p'),
        "inputs_sha256": digest('i'),
        "invocation_sha256": digest('v'),
        "conftest_sha256": digest('c'),
        "imports_sha256": digest('m'),
        "unbound_runtime_imports": 0,
        "runtime": runtime.clone(),
        "test_files": test_files.clone(),
        "collection_order": [node],
        "execution_order": [node],
        "nodes": Value::Object(report_nodes),
        "covered": [node],
        "failed": [],
        "exit": 0
    });
    let collection = json!({
        "collect_only": true,
        "source_unchanged": true,
        "source_sha256": digest('s'),
        "source_path_sha256": digest('p'),
        "inputs_sha256": digest('i'),
        "invocation_sha256": digest('v'),
        "conftest_sha256": digest('c'),
        "imports_sha256": digest('m'),
        "unbound_runtime_imports": 0,
        "runtime": runtime,
        "test_files": test_files,
        "collection_order": [node],
        "execution_order": [],
        "nodes": {},
        "covered": [],
        "failed": [],
        "exit": 0
    });
    let fresh = pytest_freshness::check(&report, &collection)?;
    assert_eq!(
        fresh.get("decision").and_then(Value::as_str),
        Some("declared_match_only")
    );
    let mut changed = collection.clone();
    if let Some(object) = changed.as_object_mut() {
        object.insert("conftest_sha256".to_owned(), Value::String(digest('x')));
    }
    let stale = pytest_freshness::check(&report, &changed)?;
    assert_eq!(stale.get("changed"), Some(&json!(["conftest_sha256"])));
    Ok(())
}

#[test]
fn order_equivalence_and_selection_payback_contracts() -> TestResult {
    let broken = report('a', &["a", "b", "c"], &["a"]);
    let fixed = report('b', &["a", "b", "c"], &[]);
    let equivalent = order_equivalence::compare(&broken, &fixed, &broken, &fixed)?;
    assert_eq!(
        equivalent.get("equivalent").and_then(Value::as_bool),
        Some(true)
    );
    let changed_reorder = report('a', &["c", "a", "b"], &["b"]);
    let changed_fixed = report('b', &["c", "a", "b"], &[]);
    let changed = order_equivalence::compare(&broken, &fixed, &changed_reorder, &changed_fixed)?;
    assert_eq!(
        changed.get("equivalent").and_then(Value::as_bool),
        Some(false)
    );
    assert!(order_equivalence::compare(&broken, &fixed, &changed_reorder, &fixed).is_err());
    let skipped = json!({
        "nodes": {"a": [["setup", "skipped"]], "b": [["call", "passed"]]}
    });
    assert!(order_equivalence::skipped_nodes(&skipped).contains("a"));
    let control =
        json!({"one": [report('a', &["a", "b", "c"], &["c"]), report('b', &["a", "b", "c"], &[])]});
    let safe = json!({"one": [
        report('a', &["c", "a", "b"], &["c"]),
        report('b', &["c", "a", "b"], &[])
    ]});
    let candidates = json!({"early": safe});
    let selected = order_selection::select(&control, &candidates)?;
    assert_eq!(
        selected.get("selected").and_then(Value::as_str),
        Some("early")
    );
    assert_eq!(
        selected.get("prefix_nodes").and_then(Value::as_u64),
        Some(1)
    );
    let mut control_pair = control
        .get("one")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut candidate_pair = safe
        .get("one")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for row in control_pair.iter_mut().chain(candidate_pair.iter_mut()) {
        if let Some(object) = row.as_object_mut() {
            object.insert("seconds".to_owned(), json!(1));
        }
    }
    let control = json!({"one": Value::Array(control_pair)});
    let candidates = json!({"early": {"one": Value::Array(candidate_pair)}});
    let mut baseline = control["one"][0].clone();
    if let Some(object) = baseline.as_object_mut() {
        object.insert("arm".to_owned(), Value::String("A".to_owned()));
        object.insert("seconds".to_owned(), json!(3));
    }
    let mut trial = candidates["early"]["one"][0].clone();
    if let Some(object) = trial.as_object_mut() {
        object.insert("arm".to_owned(), Value::String("B".to_owned()));
        object.insert("seconds".to_owned(), json!(1));
        object.insert("execution_order".to_owned(), json!(["c"]));
        object.insert("covered".to_owned(), json!(["c"]));
        object.insert("nodes".to_owned(), json!({"c": [["call", "failed"]]}));
    }
    let timings = json!({"one": [baseline.clone(), trial.clone(), trial, baseline]});
    let rejected = order_selection::payback(&control, &candidates, &timings, 2.0, "early", 7)?;
    assert!(rejected.get("selected").is_none_or(Value::is_null));
    assert_eq!(rejected.get("break_even").and_then(Value::as_i64), Some(8));
    let accepted = order_selection::payback(&control, &candidates, &timings, 2.0, "early", 8)?;
    assert_eq!(
        accepted.get("selected").and_then(Value::as_str),
        Some("early")
    );
    assert_eq!(
        accepted.get("investment_seconds").and_then(Value::as_f64),
        Some(14.0)
    );
    Ok(())
}

#[test]
fn scope_and_repair_outcome_contracts() -> TestResult {
    let digest_a = digest('a');
    let runtime = json!({
        "implementation": "cpython", "python": "3.14", "platform": "linux",
        "machine": "x", "pytest": "9"
    });
    let focused = json!({
        "report": {
            "nodes": {"focused": [["call", "passed"]]},
            "failed": [],
            "covered": ["focused"],
            "exit": 0,
            "source_unchanged": true,
            "source_sha256": digest_a.clone()
        },
        "stages": [0],
        "shell_exit": 0
    });
    let missing = scope_evidence::check(
        &digest_a,
        &["focused", "related"],
        &json!([focused.clone()]),
        false,
    )?;
    assert_eq!(missing.get("missing").and_then(Value::as_u64), Some(1));
    let masked = json!({
        "report": {
            "nodes": {
                "focused": [["call", "passed"]],
                "related": [["call", "failed"]]
            },
            "failed": [],
            "covered": ["focused"],
            "exit": 1,
            "source_unchanged": true,
            "source_sha256": digest_a.clone()
        },
        "stages": [1, 0],
        "shell_exit": 0
    });
    let masked_result =
        scope_evidence::check(&digest_a, &["focused", "related"], &json!([masked]), false)?;
    assert_eq!(masked_result.get("masked").and_then(Value::as_u64), Some(1));
    assert_eq!(
        masked_result.get("failed_nodes").and_then(Value::as_u64),
        Some(1)
    );
    let nodes = ["a", "b", "c"];
    let files = json!({"a": digest('d'), "b": digest('d'), "c": digest('d')});
    let baseline_report = json!({
        "source_unchanged": true,
        "source_sha256": digest('1'),
        "exit": 1,
        "nodes": {"a": [["call", "failed"]], "b": [["call", "passed"]], "c": [["call", "passed"]]},
        "covered": nodes,
        "failed": ["a"],
        "execution_order": nodes,
        "test_files": files.clone(),
        "runtime": runtime.clone()
    });
    let candidate_report = json!({
        "source_unchanged": true,
        "source_sha256": digest('2'),
        "exit": 0,
        "nodes": {"a": [["call", "passed"]], "b": [["call", "passed"]], "c": [["call", "passed"]]},
        "covered": nodes,
        "failed": [],
        "execution_order": nodes,
        "test_files": files,
        "runtime": runtime.clone()
    });
    let baseline = json!({"report": baseline_report, "stages": [1], "shell_exit": 1});
    let candidate = json!({"report": candidate_report, "stages": [0], "shell_exit": 0});
    let outcome = repair_outcome::compare(
        &json!(["a", "b", "c"]),
        &json!(["a"]),
        &baseline,
        &candidate,
    )?;
    assert_eq!(
        outcome.get("decision").and_then(Value::as_str),
        Some("repair_only")
    );
    assert_eq!(outcome.get("unresolved").and_then(Value::as_u64), Some(0));
    let mut faults_map = serde_json::Map::new();
    faults_map.insert(digest('1'), json!(["a"]));
    let faults = Value::Object(faults_map);
    let reference_sha = digest('2');
    let panel = repair_outcome::fault_panel(
        &json!(["a", "b", "c"]),
        &reference_sha,
        &runtime,
        &faults,
        &candidate,
        &json!([baseline]),
    )?;
    assert_eq!(
        panel.get("decision").and_then(Value::as_str),
        Some("panel_only")
    );
    assert_eq!(panel.get("detected").and_then(Value::as_u64), Some(1));
    Ok(())
}

fn git_pair_run(
    source: char,
    collection: &[&str],
    execution: &[&str],
    outcomes: &[(&str, &str, &str)],
) -> Value {
    let mut nodes = serde_json::Map::new();
    let mut failed = Vec::new();
    for &(node, phase, outcome) in outcomes {
        nodes.insert(node.to_owned(), json!([[phase, outcome]]));
        if phase == "call" && outcome == "failed" {
            failed.push(Value::String(node.to_owned()));
        }
    }
    let mut test_files = serde_json::Map::new();
    for node in collection {
        test_files.insert((*node).to_owned(), Value::String(digest('d')));
    }
    let exit = i64::from(!failed.is_empty());
    json!({
        "report": {
            "source_unchanged": true,
            "source_sha256": digest(source),
            "exit": exit,
            "nodes": Value::Object(nodes),
            "covered": execution,
            "failed": failed,
            "collection_order": collection,
            "execution_order": execution,
            "test_files": Value::Object(test_files),
            "runtime": {
                "implementation": "cpython", "python": "3.14", "platform": "linux",
                "machine": "x", "pytest": "9"
            }
        },
        "stages": [exit],
        "shell_exit": exit,
    })
}

fn git_pair_run_with_stages(
    source: char,
    collection: &[&str],
    execution: &[&str],
    outcomes: &[(&str, &str, &str)],
    stages: &[i64],
    shell_exit: i64,
) -> Value {
    let mut run = git_pair_run(source, collection, execution, outcomes);
    if let Some(object) = run.as_object_mut() {
        object.insert("stages".to_owned(), json!(stages));
        object.insert("shell_exit".to_owned(), json!(shell_exit));
    }
    run
}

#[test]
fn git_pair_rejects_abnormal_control_runs() -> TestResult {
    let inventory = ["a", "b", "c"];
    let broken = git_pair_run(
        '1',
        &inventory,
        &inventory,
        &[
            ("a", "call", "failed"),
            ("b", "call", "passed"),
            ("c", "setup", "skipped"),
        ],
    );
    let fixed = git_pair_run(
        '2',
        &inventory,
        &inventory,
        &[
            ("a", "call", "passed"),
            ("b", "call", "passed"),
            ("c", "setup", "skipped"),
        ],
    );
    for (phase, outcome, control_exit) in [
        ("setup", "skipped", 2),
        ("call", "skipped", 2),
        ("call", "xfailed", 2),
        ("setup", "failed", 2),
        ("teardown", "failed", 2),
        ("call", "failed", 1),
    ] {
        let control = git_pair_run(
            '3',
            &inventory,
            &inventory,
            &[
                ("a", "call", "failed"),
                ("b", phase, outcome),
                ("c", "setup", "skipped"),
            ],
        );
        let result = repair_outcome::grade_git_pair(&broken, &fixed, &control)?;
        assert_eq!(
            result.get("fix"),
            Some(&json!({"exit": 0, "decision": "repair_only"}))
        );
        assert_eq!(
            result
                .get("control")
                .and_then(|grade| grade.get("exit"))
                .and_then(Value::as_i64),
            Some(control_exit)
        );
        assert_eq!(
            result.get("control_reproduced").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(result.get("credited").and_then(Value::as_bool), Some(false));
    }
    Ok(())
}

#[test]
fn git_pair_rejects_failed_downstream_control_stage() -> TestResult {
    let inventory = ["a", "b"];
    let outcomes = [("a", "call", "failed"), ("b", "call", "passed")];
    let broken = git_pair_run('1', &inventory, &inventory, &outcomes);
    let fixed = git_pair_run(
        '2',
        &inventory,
        &inventory,
        &[("a", "call", "passed"), ("b", "call", "passed")],
    );
    let control = git_pair_run_with_stages('3', &inventory, &inventory, &outcomes, &[1, 2], 2);
    assert_eq!(control.get("stages"), Some(&json!([1, 2])));
    assert_eq!(control.get("shell_exit").and_then(Value::as_i64), Some(2));
    assert_eq!(
        control.get("report").and_then(|report| report.get("nodes")),
        broken.get("report").and_then(|report| report.get("nodes"))
    );
    let result = repair_outcome::grade_git_pair(&broken, &fixed, &control)?;
    assert_eq!(
        result.get("fix"),
        Some(&json!({"exit": 0, "decision": "repair_only"}))
    );
    assert_eq!(
        result
            .get("control")
            .and_then(|grade| grade.get("exit"))
            .and_then(Value::as_i64),
        Some(2)
    );
    assert_eq!(
        result.get("control_reproduced").and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(result.get("credited").and_then(Value::as_bool), Some(false));
    Ok(())
}

#[test]
fn git_pair_rejects_early_exit() -> TestResult {
    let inventory = ["a", "b", "c"];
    let broken = git_pair_run('1', &inventory, &["a"], &[("a", "call", "failed")]);
    let control = git_pair_run('3', &inventory, &["a"], &[("a", "call", "failed")]);
    let stopped = git_pair_run(
        '2',
        &inventory,
        &["a", "b"],
        &[("a", "call", "passed"), ("b", "call", "passed")],
    );
    let early = repair_outcome::grade_git_pair(&broken, &stopped, &control)?;
    assert_eq!(
        early.get("exits"),
        Some(&json!({"broken": 1, "fixed": 0, "control": 1}))
    );
    assert_eq!(early.get("credited").and_then(Value::as_bool), Some(false));
    Ok(())
}

#[test]
fn git_pair_rejects_candidate_inventory_hidden_by_fail_fast() -> TestResult {
    let inventory = ["a", "b"];
    let broken = git_pair_run('1', &inventory, &["a"], &[("a", "call", "failed")]);
    let control = git_pair_run('3', &inventory, &["a"], &[("a", "call", "failed")]);
    let dropped = git_pair_run('2', &["a"], &["a"], &[("a", "call", "passed")]);
    let changed = repair_outcome::grade_git_pair(&broken, &dropped, &control)?;
    assert_eq!(
        changed.get("fix"),
        Some(&json!({"exit": 0, "decision": "repair_only"}))
    );
    assert_eq!(
        changed.get("credited").and_then(Value::as_bool),
        Some(false)
    );
    Ok(())
}

#[test]
fn git_pair_only_complete_inventory_rejects_collection_mismatch() -> TestResult {
    let inventory = ["a", "b"];
    let outcomes = [("a", "call", "failed"), ("b", "setup", "skipped")];
    let broken = git_pair_run('1', &inventory, &inventory, &outcomes);
    let control = git_pair_run('3', &inventory, &inventory, &outcomes);
    let fixed = git_pair_run(
        '2',
        &["a", "b", "b"],
        &inventory,
        &[("a", "call", "passed"), ("b", "setup", "skipped")],
    );
    let result = repair_outcome::grade_git_pair(&broken, &fixed, &control)?;
    assert_eq!(
        result.get("fix"),
        Some(&json!({"exit": 0, "decision": "repair_only"}))
    );
    assert_eq!(
        result.get("control"),
        Some(&json!({"exit": 1, "decision": "hold"}))
    );
    assert_eq!(
        result.get("control_reproduced").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(result.get("credited").and_then(Value::as_bool), Some(false));
    Ok(())
}

#[test]
fn git_pair_credits_repair_with_reproduced_control() -> TestResult {
    let inventory = ["a", "b", "c"];
    let broken = git_pair_run(
        '1',
        &inventory,
        &inventory,
        &[
            ("a", "call", "failed"),
            ("b", "call", "passed"),
            ("c", "setup", "skipped"),
        ],
    );
    let fixed = git_pair_run(
        '2',
        &inventory,
        &inventory,
        &[
            ("a", "call", "passed"),
            ("b", "call", "passed"),
            ("c", "setup", "skipped"),
        ],
    );
    let control = git_pair_run(
        '3',
        &inventory,
        &inventory,
        &[
            ("a", "call", "failed"),
            ("b", "call", "passed"),
            ("c", "setup", "skipped"),
        ],
    );
    let result = repair_outcome::grade_git_pair(&broken, &fixed, &control)?;
    assert_eq!(
        result.get("fix"),
        Some(&json!({"exit": 0, "decision": "repair_only"}))
    );
    assert_eq!(
        result.get("control"),
        Some(&json!({"exit": 1, "decision": "hold"}))
    );
    assert_eq!(
        result.get("control_reproduced").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(result.get("credited").and_then(Value::as_bool), Some(true));
    Ok(())
}

/// Builds one `test_subject.py` receipt: the negative test fails unless
/// `negative_passed`, the positive test skips in setup when `positive_skipped`.
fn subject_run(source: char, negative_passed: bool, positive_skipped: bool) -> Value {
    let ids = [
        "test_subject.py::test_negative",
        "test_subject.py::test_zero",
        "test_subject.py::test_positive",
    ];
    let mut nodes = serde_json::Map::new();
    nodes.insert(
        ids[0].to_owned(),
        json!([["call", if negative_passed { "passed" } else { "failed" }]]),
    );
    nodes.insert(ids[1].to_owned(), json!([["call", "passed"]]));
    nodes.insert(
        ids[2].to_owned(),
        if positive_skipped {
            json!([["setup", "skipped"]])
        } else {
            json!([["call", "passed"]])
        },
    );
    let mut test_files = serde_json::Map::new();
    for id in ids {
        test_files.insert(id.to_owned(), Value::String(digest('d')));
    }
    let mut covered = vec![json!(ids[0]), json!(ids[1])];
    if !positive_skipped {
        covered.push(json!(ids[2]));
    }
    let failed: Vec<&str> = if negative_passed {
        Vec::new()
    } else {
        vec![ids[0]]
    };
    let exit = i64::from(!failed.is_empty());
    let report = json!({
        "source_unchanged": true,
        "source_sha256": digest(source),
        "exit": exit,
        "nodes": Value::Object(nodes),
        "covered": covered,
        "failed": failed,
        "collection_order": ids,
        "execution_order": ids,
        "test_files": Value::Object(test_files),
        "runtime": {
            "implementation": "cpython", "python": "3.14", "platform": "linux",
            "machine": "x", "pytest": "9"
        }
    });
    json!({"report": report, "stages": [exit], "shell_exit": exit})
}

#[test]
fn repair_outcome_reports_setup_skips_and_required_observations() -> TestResult {
    let ids = [
        "test_subject.py::test_negative",
        "test_subject.py::test_zero",
        "test_subject.py::test_positive",
    ];
    let run_panel = |panel: &Value| -> Result<
        hermes_evolve_verification::cli::CliOutcome,
        Box<dyn std::error::Error>,
    > {
        let text = panel.to_string();
        let transport = MemoryTransport::new(&[("panel.json", &text)]);
        Ok(run_with_transport(
            &arguments(&["repair-outcome", "panel.json"]),
            &transport,
        ))
    };

    let broken = subject_run('1', false, false);
    let fixed = subject_run('2', true, false);
    let credited = run_panel(&json!({
        "required": ids,
        "targets": [ids[0]],
        "baseline": broken,
        "candidate": fixed,
    }))?;
    assert_eq!(credited.exit_code, 0);
    assert_eq!(credited.stderr, "");
    let credited: Value = serde_json::from_str(&credited.stdout)?;
    assert_eq!(credited["decision"], json!("repair_only"));
    assert_eq!(credited["skipped"], json!(0));

    // A required test that skips on both sides stays creditable, but never
    // silently.
    let unrun = [subject_run('1', false, true), subject_run('2', true, true)];
    let outcome = run_panel(&json!({
        "required": ids,
        "targets": [ids[0]],
        "baseline": unrun[0],
        "candidate": unrun[1],
    }))?;
    assert_eq!(outcome.exit_code, 0);
    let result: Value = serde_json::from_str(&outcome.stdout)?;
    assert_eq!(result["decision"], json!("repair_only"));
    assert_eq!(result["missing"], json!(0));
    assert_eq!(result["skipped"], json!(1));

    // Only the tests a caller names in advance turn that skip into a hold.
    for (critical, code, unobserved) in [
        (json!([ids[0], ids[1]]), 0, 0),
        (json!([ids[1], ids[2]]), 1, 1),
        (json!([]), 2, 0),
        (Value::Null, 2, 0),
        (json!(ids[2]), 2, 0),
        (json!([ids[2], ids[2]]), 2, 0),
        (json!([ids[2], "test_subject.py::test_typo"]), 2, 0),
    ] {
        let outcome = run_panel(&json!({
            "required": ids,
            "targets": [ids[0]],
            "baseline": unrun[0],
            "candidate": unrun[1],
            "require_observed": critical,
        }))?;
        assert_eq!(outcome.exit_code, code);
        if code == 2 {
            assert!(
                outcome.stderr.contains("require_observed"),
                "{}",
                outcome.stderr
            );
            assert_eq!(outcome.stdout, "");
        } else {
            let mut expected = result.clone();
            expected["unobserved"] = json!(unobserved);
            expected["decision"] = json!(if code == 0 { "repair_only" } else { "hold" });
            let got: Value = serde_json::from_str(&outcome.stdout)?;
            assert_eq!(got, expected);
        }
    }
    Ok(())
}

#[test]
fn git_pair_reports_setup_skips_per_run() -> TestResult {
    let inventory = [
        "test_subject.py::test_platform",
        "test_subject.py::test_neg",
        "test_subject.py::test_limit",
    ];
    let broken = git_pair_run(
        '1',
        &inventory,
        &inventory,
        &[
            ("test_subject.py::test_platform", "setup", "skipped"),
            ("test_subject.py::test_neg", "call", "failed"),
            ("test_subject.py::test_limit", "call", "passed"),
        ],
    );
    let control = git_pair_run(
        '3',
        &inventory,
        &inventory,
        &[
            ("test_subject.py::test_platform", "setup", "skipped"),
            ("test_subject.py::test_neg", "call", "failed"),
            ("test_subject.py::test_limit", "call", "passed"),
        ],
    );
    for limit_skipped in [false, true] {
        let limit = if limit_skipped {
            ("test_subject.py::test_limit", "setup", "skipped")
        } else {
            ("test_subject.py::test_limit", "call", "passed")
        };
        let fixed = git_pair_run(
            '2',
            &inventory,
            &inventory,
            &[
                ("test_subject.py::test_platform", "setup", "skipped"),
                ("test_subject.py::test_neg", "call", "passed"),
                limit,
            ],
        );
        let result = repair_outcome::grade_git_pair(&broken, &fixed, &control)?;
        let credited = !limit_skipped;
        assert_eq!(
            result["failing_before"],
            json!(["test_subject.py::test_neg"])
        );
        assert_eq!(result["credited"], json!(credited));
        // `nodes` counts tests that never ran; the report must say how many,
        // for each run.
        assert_eq!(result["nodes"], json!(3));
        assert_eq!(
            result["skipped"],
            json!({"broken": 1, "fixed": if credited { 1 } else { 2 }, "control": 1})
        );
        if !credited {
            // The fix also made a passing test skip itself: never hidden.
            let decision = result["fix"]["decision"].as_str().ok_or("fix decision")?;
            assert!(decision.contains("skipped nodes differ"), "{decision}");
        }
    }
    Ok(())
}

#[test]
fn git_pair_holds_named_critical_tests_that_never_run() -> TestResult {
    let inventory = [
        "test_subject.py::test_neg",
        "test_subject.py::test_pos",
        "test_guarded.py::test_critical",
        "test_guarded.py::test_platform",
    ];
    let broken = git_pair_run(
        '1',
        &inventory,
        &inventory,
        &[
            ("test_subject.py::test_neg", "call", "failed"),
            ("test_subject.py::test_pos", "call", "passed"),
            ("test_guarded.py::test_critical", "setup", "skipped"),
            ("test_guarded.py::test_platform", "setup", "skipped"),
        ],
    );
    let control = git_pair_run(
        '3',
        &inventory,
        &inventory,
        &[
            ("test_subject.py::test_neg", "call", "failed"),
            ("test_subject.py::test_pos", "call", "passed"),
            ("test_guarded.py::test_critical", "setup", "skipped"),
            ("test_guarded.py::test_platform", "setup", "skipped"),
        ],
    );
    let fixed = git_pair_run(
        '2',
        &inventory,
        &inventory,
        &[
            ("test_subject.py::test_neg", "call", "passed"),
            ("test_subject.py::test_pos", "call", "passed"),
            ("test_guarded.py::test_critical", "setup", "skipped"),
            ("test_guarded.py::test_platform", "setup", "skipped"),
        ],
    );

    let result = repair_outcome::grade_git_pair_observed(&broken, &fixed, &control, &[])?;
    assert_eq!(result["credited"], json!(true));
    assert_eq!(result["skipped"]["fixed"], json!(2));
    assert!(result.get("unobserved").is_none());

    let named = vec!["test_subject.py::test_pos".to_owned()];
    let result = repair_outcome::grade_git_pair_observed(&broken, &fixed, &control, &named)?;
    assert_eq!(result["credited"], json!(true));
    assert_eq!(result["unobserved"], json!([]));

    let critical = vec![
        "test_subject.py::test_pos".to_owned(),
        "test_guarded.py::test_critical".to_owned(),
    ];
    let result = repair_outcome::grade_git_pair_observed(&broken, &fixed, &control, &critical)?;
    assert_eq!(result["credited"], json!(false));
    assert_eq!(
        result["unobserved"],
        json!(["test_guarded.py::test_critical"])
    );
    assert_eq!(result["fix"], json!({"exit": 1, "decision": "hold"}));
    assert_eq!(result["control_reproduced"], json!(true));

    // A module-level skip collects nothing, so `skipped` cannot show it; a
    // typo names nothing at all.
    for node in [
        "test_module.py::test_gone",
        "test_subject.py::test_typo",
        "",
    ] {
        match repair_outcome::grade_git_pair_observed(&broken, &fixed, &control, &[node.to_owned()])
        {
            Ok(value) => return Err(format!("unknown node was accepted: {value}").into()),
            Err(error) => {
                let text = error.to_string();
                assert!(text.contains("not collected"), "{text}");
                assert!(text.contains(&format!("'{node}'")), "{text}");
            }
        }
    }
    Ok(())
}

#[test]
fn repair_edits_checkpoint_controller_and_resources_contracts() -> TestResult {
    let temp = tempdir()?;
    let base = temp.path().join("base");
    let work = temp.path().join("work");
    let store = temp.path().join("private");
    fs::create_dir_all(base.join("agent"))?;
    fs::create_dir_all(work.join("agent"))?;
    for name in ["a.py", "b.py"] {
        fs::write(base.join("agent").join(name), b"old")?;
        fs::write(work.join("agent").join(name), b"old")?;
    }
    fs::write(work.join("agent/a.py"), b"new\r\n")?;
    let edits = repair_edits::collect(&work, &base);
    assert_eq!(edits.get("eligible").and_then(Value::as_bool), Some(true));
    assert_eq!(
        edits
            .get("patches")
            .and_then(|value| value.get("agent/a.py"))
            .and_then(Value::as_str),
        Some("new\r\n")
    );
    fs::write(work.join("private.txt"), b"outside")?;
    let refused = repair_edits::collect(&work, &base);
    assert_eq!(
        refused
            .get("rejected")
            .and_then(|value| value.get("outside"))
            .and_then(Value::as_u64),
        Some(1)
    );
    fs::remove_file(work.join("private.txt"))?;
    let first = repair_checkpoint::capture(&work, &base, &store, 1)?;
    let sha = first
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or(VerificationError::Integrity("missing digest".to_owned()))?
        .to_owned();
    let recovered = repair_checkpoint::recover(&base, &store, &sha)?;
    assert_eq!(
        recovered.get("agent/a.py").map(String::as_str),
        Some("new\r\n")
    );
    fs::write(base.join("agent/b.py"), b"drift")?;
    assert!(repair_checkpoint::recover(&base, &store, &sha).is_err());
    fs::write(base.join("agent/b.py"), b"old")?;
    fs::write(work.join("agent/a.py"), b"second")?;
    let second = repair_checkpoint::capture(&work, &base, &store, 2)?;
    let calls = Arc::new(AtomicUsize::new(0));
    let contract = digest('c');
    let counter = Arc::clone(&calls);
    let mut session = repair_checkpoint::speculative_grade(
        &base,
        &store,
        &first,
        &contract,
        move |edits, _contract| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(json!({
                "content": edits.get("agent/a.py").map_or_default(String::as_str)
            }))
        },
    )?;
    let first_grade = session.finish(&first, &contract)?;
    assert_eq!(
        first_grade.get("content").and_then(Value::as_str),
        Some("new\r\n")
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let counter = Arc::clone(&calls);
    let mut session = repair_checkpoint::speculative_grade(
        &base,
        &store,
        &first,
        &contract,
        move |edits, _contract| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(json!({
                "content": edits.get("agent/a.py").map_or_default(String::as_str)
            }))
        },
    )?;
    let second_grade = session.finish(&second, &contract)?;
    assert_eq!(
        second_grade.get("content").and_then(Value::as_str),
        Some("second")
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    Ok(())
}

#[test]
fn repair_controller_and_resources_contracts() -> TestResult {
    let mut trials = vec![Some("b"), Some("c"), None, Some("d")].into_iter();
    let mut propose =
        move |_source: &str, _evidence: &Value| (trials.next().flatten().map(str::to_owned), 3_i64);
    let verify = |source: &str| -> Option<(String, BTreeMap<String, bool>)> {
        let failures = match source {
            "a" => "xyz",
            "b" => "xy",
            "c" => "z",
            "d" => "",
            _ => return None,
        };
        let results: BTreeMap<String, bool> = "xyz"
            .chars()
            .map(|case| (case.to_string(), !failures.contains(case)))
            .collect();
        Some((source.to_owned(), results))
    };
    let control = repair_controller::run(
        "a",
        ["x", "y", "z"],
        verify,
        |source| Some(json!(format!("case-{source}"))),
        &mut propose,
        12,
        3,
        5,
    )?;
    assert_eq!(control.get("source").and_then(Value::as_str), Some("d"));
    assert_eq!(control.get("spent").and_then(Value::as_i64), Some(12));
    assert_eq!(control.get("stop").and_then(Value::as_str), Some("passed"));
    let decisions: Vec<&str> = control
        .get("ledger")
        .and_then(Value::as_array)
        .map_or_default(|rows| {
            rows.iter()
                .filter_map(|row| row.get("decision").and_then(Value::as_str))
                .collect()
        });
    assert_eq!(
        decisions,
        vec!["advance", "regression", "invalid", "advance"]
    );
    let cases = vec![digest('a'), digest('b')];
    let resource_sha = digest('1');
    let candidate_sha = digest('2');
    let samples = json!([[digest('a'), true, 100], [digest('b'), true, 200]]);
    let baseline_samples = json!([[digest('a'), true, 100], [digest('b'), true, 100]]);
    let baseline = json!({
        "report": {"source_sha256": resource_sha, "runtime": {"v": 1}},
        "resources": {
            "source_sha256": resource_sha, "runtime": {"v": 1},
            "peak_rss_bytes": 200, "samples": baseline_samples
        }
    });
    let candidate = json!({
        "report": {"source_sha256": candidate_sha, "runtime": {"v": 1}},
        "resources": {
            "source_sha256": candidate_sha, "runtime": {"v": 1},
            "peak_rss_bytes": 400, "samples": samples
        }
    });
    let resource = repair_resources::screen(&baseline, &candidate, &cases, 150, 200)?;
    assert_eq!(resource.get("correct").and_then(Value::as_bool), Some(true));
    assert_eq!(resource.get("cpu_ok").and_then(Value::as_bool), Some(true));
    assert_eq!(resource.get("rss_ok").and_then(Value::as_bool), Some(true));
    let failed = repair_resources::screen(&baseline, &candidate, &cases, 149, 200)?;
    assert_eq!(failed.get("cpu_ok").and_then(Value::as_bool), Some(false));
    Ok(())
}

#[cfg(unix)]
#[test]
fn repair_sources_flags_symlink_alias_bytecode() -> TestResult {
    let temp = tempdir()?;
    let root = temp.path().join("root");
    let runtime = root.join("runtime");
    fs::create_dir_all(&runtime)?;
    let old = b"return_old = 1";
    fs::write(runtime.join("catalog.py"), old)?;
    std::os::unix::fs::symlink("catalog.py", runtime.join("compat.py"))?;
    let targets = repair_sources::targets_value(&[SourceTarget {
        path: "runtime/catalog.py".to_owned(),
        parent: harness::sha256(old),
        fix: harness::sha256(b"return_new = 2"),
    }]);
    let clean = repair_sources::audit(&root, &targets)?;
    assert_eq!(clean.get("ok").and_then(Value::as_bool), Some(true));

    let cache = runtime.join("__pycache__");
    fs::create_dir_all(&cache)?;
    let alias_cache = cache.join("compat.cpython-312.pyc");
    fs::write(&alias_cache, b"bytecode")?;
    let direct = repair_sources::audit(&root, &targets)?;
    assert_eq!(direct.get("ok").and_then(Value::as_bool), Some(false));
    assert_eq!(
        direct.pointer("/rows/0/bytecode"),
        Some(&json!(["runtime/__pycache__/compat.cpython-312.pyc"]))
    );

    fs::remove_file(&alias_cache)?;
    let alias_legacy = runtime.join("compat.pyc");
    fs::write(&alias_legacy, b"bytecode")?;
    let legacy = repair_sources::audit(&root, &targets)?;
    assert_eq!(legacy.get("ok").and_then(Value::as_bool), Some(false));
    assert_eq!(
        legacy.pointer("/rows/0/bytecode"),
        Some(&json!(["runtime/compat.pyc"]))
    );

    fs::remove_file(&alias_legacy)?;
    let prefix = temp.path().join("cache");
    let mirrored_runtime = prefix.join(runtime.strip_prefix("/")?);
    fs::create_dir_all(&mirrored_runtime)?;
    fs::write(mirrored_runtime.join("compat.cpython-312.pyc"), b"bytecode")?;
    let redirected = repair_sources::audit_with_cache(&root, &targets, Some(&prefix))?;
    assert_eq!(redirected.get("ok").and_then(Value::as_bool), Some(false));
    assert_eq!(
        redirected.pointer("/rows/0/bytecode"),
        Some(&json!(["prefix:runtime/compat.cpython-312.pyc"]))
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn repair_sources_refuses_linked_directories() -> TestResult {
    let temp = tempdir()?;
    let root = temp.path().join("root");
    let outside = temp.path().join("outside");
    fs::create_dir_all(root.join("runtime"))?;
    fs::create_dir_all(&outside)?;
    let old = b"return_old = 1";
    fs::write(root.join("runtime/catalog.py"), old)?;
    fs::write(outside.join("copied.py"), b"return_new = 2")?;
    std::os::unix::fs::symlink(&outside, root.join("runtime/linked"))?;
    let targets = repair_sources::targets_value(&[SourceTarget {
        path: "runtime/catalog.py".to_owned(),
        parent: harness::sha256(old),
        fix: harness::sha256(b"return_new = 2"),
    }]);
    assert!(repair_sources::audit(&root, &targets).is_err());
    Ok(())
}

#[test]
fn repair_sources_and_workload_contracts() -> TestResult {
    let temp = tempdir()?;
    let root = temp.path();
    let runtime = root.join("runtime");
    fs::create_dir_all(&runtime)?;
    let source = runtime.join("catalog.py");
    let old = b"return_old = 1";
    let fixed = b"return_new = 2";
    fs::write(&source, old)?;
    let targets = repair_sources::targets_value(&[SourceTarget {
        path: "runtime/catalog.py".to_owned(),
        parent: harness::sha256(old),
        fix: harness::sha256(fixed),
    }]);
    let clean = repair_sources::audit(root, &targets)?;
    assert_eq!(clean.get("ok").and_then(Value::as_bool), Some(true));
    fs::write(root.join("renamed.py"), fixed)?;
    let copied = repair_sources::audit(root, &targets)?;
    assert_eq!(copied.get("ok").and_then(Value::as_bool), Some(false));
    assert_eq!(
        copied
            .get("rows")
            .and_then(Value::as_array)
            .and_then(|rows| rows.first())
            .and_then(|row| row.get("copies")),
        Some(&json!(["renamed.py"]))
    );
    fs::remove_file(root.join("renamed.py"))?;
    let cache = runtime.join("__pycache__");
    fs::create_dir_all(&cache)?;
    fs::write(cache.join("catalog.cpython-312.pyc"), b"bytecode")?;
    let cached = repair_sources::audit(root, &targets)?;
    assert_eq!(cached.get("ok").and_then(Value::as_bool), Some(false));
    let (code, report) = repair_sources::cli_main(root, "not json");
    assert_eq!(code, 2);
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(false));
    let mix_arm = |id: &str, cost: i64, verified: bool| {
        json!({
            "verified": verified,
            "receipts": [{
                "id": id, "provider": "p", "models": ["m"],
                "prompt": 10, "output": 5, "cost": cost
            }]
        })
    };
    let pairs = json!([
        {
            "id": "p1", "family": "f", "stratum": "s",
            "control": mix_arm("r1", 10, true),
            "variant": mix_arm("r2", 8, true)
        },
        {
            "id": "p2", "family": "g", "stratum": "s",
            "control": mix_arm("r3", 10, true),
            "variant": mix_arm("r4", 8, true)
        }
    ]);
    let weights = json!({"s": 1});
    let mix = workload_mix::screen("m", "p", &pairs, &weights, 20)?;
    assert_eq!(mix.get("hold").and_then(Value::as_bool), Some(false));
    let strict = workload_mix::screen("m", "p", &pairs, &weights, 21)?;
    assert_eq!(strict.get("hold").and_then(Value::as_bool), Some(true));
    let target_counts = json!({"single": 1, "multi": 99});
    let planned = json!({"single": 10});
    let preflight = workload_preflight::screen(&target_counts, &planned, 9)?;
    assert_eq!(preflight.get("missing"), Some(&json!(["multi"])));
    assert_eq!(
        preflight.get("replacements").and_then(Value::as_u64),
        Some(9)
    );
    let proposal = preflight
        .get("proposal")
        .cloned()
        .ok_or(VerificationError::Integrity("missing proposal".to_owned()))?;
    let settled = workload_preflight::screen(&target_counts, &proposal, 9)?;
    assert_eq!(settled.get("hold").and_then(Value::as_bool), Some(false));
    let reach = workload_reach::screen("search", 1000, 20, 4, 3, 1, 50, 3)?;
    assert_eq!(
        reach.get("decision").and_then(Value::as_str),
        Some("insufficient_evidence")
    );
    let below = workload_reach::screen("search", 1000, 20, 4, 3, 0, 50, 3)?;
    assert_eq!(
        below.get("decision").and_then(Value::as_str),
        Some("below_floor")
    );
    let ready = workload_reach::screen("search", 1000, 20, 5, 3, 0, 50, 3)?;
    assert_eq!(
        ready.get("decision").and_then(Value::as_str),
        Some("trial_candidate")
    );
    Ok(())
}

#[test]
fn decision_and_selection_instruments_contracts() -> TestResult {
    let observation = digest('a');
    let cases = json!([
        {"id": "1", "observation": observation, "accepts": ["private", "b"]},
        {"id": "2", "observation": observation, "accepts": ["b", "c"]},
        {"id": "3", "observation": observation, "accepts": ["private", "c"]},
        {"id": "4", "observation": digest('b'), "accepts": ["d"]}
    ]);
    let ceiling = decision_ceiling::screen_default(&cases)?;
    assert_eq!(
        ceiling.get("decision").and_then(Value::as_str),
        Some("hold")
    );
    assert_eq!(ceiling.get("min_errors").and_then(Value::as_u64), Some(1));
    assert_eq!(ceiling.get("max_correct").and_then(Value::as_u64), Some(3));
    assert!(!canonical_string(&ceiling)?.contains("private"));
    let recheck_cases = json!([
        {"id": "0", "observation": observation, "accepts": ["retry", "probe"]},
        {"id": "1", "observation": observation, "accepts": ["skip", "probe"]},
        {"id": "2", "observation": digest('b'), "accepts": ["skip", "probe"]}
    ]);
    let within = decision_ceiling::screen(&recheck_cases, None, None, Some("probe"), Some(2))?;
    assert_eq!(within.get("min_rechecks").and_then(Value::as_u64), Some(2));
    assert_eq!(
        within.get("decision").and_then(Value::as_str),
        Some("screen_only")
    );
    let exceeded = decision_ceiling::screen(&recheck_cases, None, None, Some("probe"), Some(1))?;
    assert_eq!(
        exceeded.get("decision").and_then(Value::as_str),
        Some("hold")
    );
    assert!(
        decision_ceiling::screen(&recheck_cases, None, None, Some("probe"), Some(-1),).is_err()
    );
    let records = json!({
        "0": {"error": "private", "count": 0},
        "1": {"count": 0, "results": []},
        "2": {"count": 0, "results": ["private"]}
    });
    let context = decision_ceiling::discover(&records)?;
    assert_eq!(
        context
            .get("0")
            .and_then(|row| row.get("error"))
            .and_then(Value::as_str),
        Some("str:filled")
    );
    let training = json!([
        {"id": "1", "family": "x", "observation": digest('a'), "verified": true},
        {"id": "2", "family": "x", "observation": digest('a'), "verified": true},
        {"id": "3", "family": "y", "observation": digest('b'), "verified": false},
        {"id": "4", "family": "z", "observation": digest('b'), "verified": false}
    ]);
    let target = json!([
        {"id": "5", "family": "private", "observation": digest('a')},
        {"id": "6", "family": "private", "observation": digest('b')},
        {"id": "7", "family": "t", "observation": digest('c')}
    ]);
    let support = decision_support::screen(&training, &target, 2)?;
    assert_eq!(support.get("hold").and_then(Value::as_bool), Some(true));
    assert_eq!(support.get("unseen").and_then(Value::as_u64), Some(1));
    assert_eq!(support.get("sparse").and_then(Value::as_u64), Some(1));
    assert_eq!(support.get("no_positive").and_then(Value::as_u64), Some(1));
    let plan = json!({"A": {"a": true, "b": true, "c": true, "z": false}});
    let bounds = selection_bounds::bounds(&plan, &json!({}), true)?;
    assert_eq!(bounds.get("next").and_then(Value::as_str), Some("z"));
    assert_eq!(
        bounds.get("width_drop").and_then(Value::as_str),
        Some("1/4")
    );
    assert_eq!(bounds.get("hold").and_then(Value::as_bool), Some(true));
    let zero = BigRational::from_integer(BigInt::from(0));
    let minus_one = BigRational::from_integer(BigInt::from(-1));
    let two = BigRational::from_integer(BigInt::from(2));
    let four = BigRational::from_integer(BigInt::from(4));
    let minus_three = BigRational::from_integer(BigInt::from(-3));
    let rows = vec![
        vec![(zero.clone(), zero.clone()), (minus_one.clone(), four)],
        vec![(minus_one.clone(), minus_one.clone()), (two, minus_three)],
    ];
    assert_eq!(selector_ceiling::classify(&rows), "possible");
    assert_eq!(
        selector_ceiling::classify_with_limit(&rows, 1),
        "unresolved"
    );

    // The per-case overhead passes only as an exact number: an integer or a
    // decimal the parser preserved. A binary float is refused by name.
    let pairs = json!([{
        "id": "p1",
        "control": {"verified": true, "elapsed_ns": 100, "receipts": [
            {"id": "c1", "provider": "p", "models": ["m"], "prompt": 40, "output": 7, "cost": 10}
        ]},
        "variant": {"verified": true, "elapsed_ns": 100, "receipts": [
            {"id": "v1", "provider": "p", "models": ["m"], "prompt": 40, "output": 7, "cost": 8}
        ]}
    }]);
    let refused = |overhead: &Value| {
        matches!(
            selector_ceiling::screen("m", "p", &pairs, 20, None, overhead, 0),
            Err(VerificationError::Value(ref message))
                if message == "expected nonnegative per-case overhead"
        )
    };
    let float_cost = Value::Number(
        Number::from_f64(1.5).ok_or(VerificationError::Value("bad float".to_owned()))?,
    );
    assert!(refused(&float_cost));
    assert!(refused(&parse_unique("1.5")?));
    assert!(refused(&parse_decimal("-1.5")?));
    for exact in [parse_decimal("1.5")?, json!(1)] {
        assert!(selector_ceiling::screen("m", "p", &pairs, 20, None, &exact, 0).is_ok());
    }
    Ok(())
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
fn cli_transport_and_exit_code_contracts() -> TestResult {
    let reach = r#"{"unit":"search","total":1000,"eligible":20,"matched":5,"families":3,"unknown":0,"min_bps":50,"min_families":3}"#;
    let transport = MemoryTransport::new(&[("reach.json", reach)]);
    let outcome = run_with_transport(&arguments(&["workload-reach", "reach.json"]), &transport);
    assert_eq!(outcome.exit_code, 0);
    let output = parse_unique(&outcome.stdout)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("trial_candidate")
    );
    let invalid = r#"{"unit":"search","total":100,"eligible":10,"matched":true,"families":1,"unknown":0,"min_bps":50,"min_families":1}"#;
    let transport = MemoryTransport::new(&[("invalid.json", invalid)]);
    let outcome = run_with_transport(&arguments(&["workload-reach", "invalid.json"]), &transport);
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure:"));
    let plan = r#"{"A":{"a":true,"b":true,"c":true,"z":false}}"#;
    let plan_digest = harness::sha256(plan.as_bytes());
    let transport = MemoryTransport::new(&[("plan.json", plan), ("observed.json", "{}")]);
    let outcome = run_with_transport(
        &arguments(&[
            "selection-bounds",
            "plan.json",
            "observed.json",
            "--sha256",
            plan_digest.as_str(),
            "--next",
        ]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 1);
    let output = parse_unique(&outcome.stdout)?;
    assert_eq!(output.get("next").and_then(Value::as_str), Some("z"));
    assert_eq!(
        output.get("width_drop").and_then(Value::as_str),
        Some("1/4")
    );
    let wrong_digest = digest('0');
    let outcome = run_with_transport(
        &arguments(&[
            "selection-bounds",
            "plan.json",
            "observed.json",
            "--sha256",
            wrong_digest.as_str(),
        ]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 2);
    let outcome = run_with_transport(&arguments(&["unknown-command"]), &transport);
    assert_eq!(outcome.exit_code, 2);
    Ok(())
}

#[test]
fn cli_instrument_batch1_contracts() -> TestResult {
    let witness = serde_json::to_string(&json!([
        [
            digest('a'),
            digest('b'),
            digest('c'),
            digest('c'),
            digest('b'),
            digest('d'),
            digest('d'),
            digest('b')
        ],
        [
            digest('e'),
            digest('f'),
            digest('g'),
            digest('f'),
            digest('g'),
            digest('h'),
            digest('f'),
            digest('h')
        ]
    ]))?;
    let rogue = serde_json::to_string(&json!({
        "model": "m",
        "provider": "p",
        "minimum_percent": 1,
        "required": ["instructions"],
        "cases": [{
            "model": "m",
            "provider": "p",
            "family": "family",
            "id": "case",
            "rules": {"instructions": {"ready": 1, "first": 2}},
            "deliveries": [{"batch": 1, "tokens": 1}],
            "baseline": 10,
            "initial": 1
        }],
        "rogue_key": true
    }))?;
    let transport = MemoryTransport::new(&[
        ("witness.json", witness.as_str()),
        ("bad.json", "{"),
        ("plan.json", "{}"),
        ("evidence.json", "{}"),
        ("rogue.json", rogue.as_str()),
    ]);
    let outcome = run_with_transport(&arguments(&["blind-witness", "witness.json"]), &transport);
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.stderr, "");
    let output = parse_unique(&outcome.stdout)?;
    assert_eq!(
        output.get("selected"),
        Some(&json!([digest('a'), digest('e')]))
    );

    let outcome = run_with_transport(&arguments(&["batch-payback", "bad.json"]), &transport);
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure: ValueError:"));

    let outcome = run_with_transport(
        &arguments(&["instruction-timing", "rogue.json"]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure: ValueError:"));

    let wrong_digest = digest('0');
    let outcome = run_with_transport(
        &arguments(&[
            "dispatch-contract",
            "plan.json",
            "evidence.json",
            "--sha256",
            wrong_digest.as_str(),
        ]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.contains("dispatch plan digest mismatch"));
    Ok(())
}

#[test]
fn cli_instrument_batch2_contracts() -> TestResult {
    let collisions = serde_json::to_string(&json!({
        "cases": [
            {
                "id": "a",
                "outcome": "pass",
                "control": digest('a'),
                "candidate": digest('b')
            },
            {
                "id": "b",
                "outcome": "fail",
                "control": digest('c'),
                "candidate": digest('d')
            }
        ]
    }))?;
    let mut rogue_cases = serde_json::from_str::<Value>(&collisions)?;
    rogue_cases["rogue_key"] = json!(true);
    let rogue_cases = serde_json::to_string(&rogue_cases)?;
    let probe = |request: &str, state: &str, passed: bool| {
        json!({
            "request": request,
            "state": state,
            "check": "p1",
            "passed": passed,
            "contract": digest('a'),
            "fixture": digest('b')
        })
    };
    let clean_state = digest('1');
    let fault_state = digest('2');
    let probes = json!({
        "clean": {
            "state": clean_state.clone(),
            "id": "clean",
            "reference": [probe("clean", &clean_state, true)],
            "candidate": [probe("clean", &clean_state, true)]
        },
        "faults": {
            "f1": {
                "state": fault_state.clone(),
                "id": "fault",
                "reference": [probe("fault", &fault_state, false)],
                "candidate": [probe("fault", &fault_state, false)]
            }
        }
    });
    let mut rogue_probes = probes.clone();
    rogue_probes["rogue_key"] = json!(true);
    let probes = serde_json::to_string(&probes)?;
    let rogue_probes = serde_json::to_string(&rogue_probes)?;
    let lifecycle = serde_json::to_string(&json!({
        "parent_before": "11",
        "first_read": "absent",
        "rotated": "42",
        "sibling_read": "absent",
        "child_retry": "41",
        "sibling_after": "17",
        "parent_after": "11",
        "reset": "absent",
        "live_children": 0,
        "tracked_children": 0
    }))?;
    let plan = serde_json::to_string(&json!({"proposal": ["base", "left", "right", "joint"]}))?;
    let builds = serde_json::to_string(&json!({
        "base": {"case": false},
        "left": {"case": false},
        "right": {"case": false},
        "joint": {"case": true}
    }))?;
    let transport = MemoryTransport::new(&[
        ("collisions.json", collisions.as_str()),
        ("rogue-cases.json", rogue_cases.as_str()),
        ("probes.json", probes.as_str()),
        ("rogue-probes.json", rogue_probes.as_str()),
        ("lifecycle.json", lifecycle.as_str()),
        ("plan.json", plan.as_str()),
        ("builds.json", builds.as_str()),
        ("bad.json", "{"),
    ]);
    let outcome = run_with_transport(&arguments(&["route-support", "bad.json"]), &transport);
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure: ValueError:"));
    let outcome = run_with_transport(
        &arguments(&["outcome-collisions", "rogue-cases.json"]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure: ValueError:"));
    let outcome = run_with_transport(
        &arguments(&["probe-preservation", "probes.json"]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.stderr, "");
    let outcome = run_with_transport(
        &arguments(&["probe-preservation", "rogue-probes.json"]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure: ValueError:"));
    let outcome = run_with_transport(&arguments(&["union-grades", "plan.json"]), &transport);
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(outcome.stderr.starts_with("integrity failure: ValueError:"));
    let outcome = run_with_transport(
        &arguments(&["outcome-collisions", "collisions.json"]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.stderr, "");
    let output = parse_unique(&outcome.stdout)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("screen_only")
    );
    let outcome = run_with_transport(
        &arguments(&["kernel-lifecycle", "lifecycle.json"]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.stderr, "");
    let output = parse_unique(&outcome.stdout)?;
    assert_eq!(
        output.get("decision").and_then(Value::as_str),
        Some("probe_only")
    );
    let outcome = run_with_transport(
        &arguments(&["union-grades", "plan.json", "builds.json"]),
        &transport,
    );
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.stderr, "");
    let output = parse_unique(&outcome.stdout)?;
    assert_eq!(output.get("proposal").and_then(Value::as_bool), Some(true));
    Ok(())
}

#[test]
fn bounded_reads_and_symlink_refusal_contract() -> TestResult {
    let temp = tempdir()?;
    let file = temp.path().join("small.txt");
    fs::write(&file, b"hello")?;
    assert_eq!(util::read_bounded(&file, 5)?, b"hello".to_vec());
    assert!(util::read_bounded(&file, 4).is_err());
    assert_eq!(util::python_round_int(2.5), Some(2));
    assert_eq!(util::python_round_int(3.5), Some(4));
    assert_eq!(util::round_six(1.0 / 3.0), 0.333333);
    assert_eq!(util::exact_sum(&[0.1, 0.2])?, 0.30000000000000004);
    let json_file = temp.path().join("facts.json");
    let papers = sample_papers(3);
    let bytes = serde_json::to_vec(&Value::Array(papers_json(&papers)))?;
    fs::write(&json_file, bytes)?;
    let loaded = load_papers(&json_file)?;
    assert_eq!(loaded.len(), 3);
    #[cfg(unix)]
    {
        let link = temp.path().join("link.txt");
        std::os::unix::fs::symlink(&file, &link)?;
        assert!(util::read_bounded(&link, 100).is_err());
        let socket = temp.path().join("sock");
        let _listener = std::os::unix::net::UnixListener::bind(&socket)?;
        assert!(util::read_bounded(&socket, 100).is_err());
        let dev_null = std::path::Path::new("/dev/null");
        if dev_null.exists() {
            assert!(util::read_bounded(dev_null, 100).is_err());
        }
        let fifo = temp.path().join("fifo");
        if std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|status| status.success())
        {
            assert!(util::read_bounded(&fifo, 100).is_err());
        }
        let work = temp.path().join("work");
        let base = temp.path().join("base");
        fs::create_dir_all(work.join("agent"))?;
        fs::create_dir_all(base.join("agent"))?;
        fs::write(base.join("agent/a.py"), b"old")?;
        fs::write(work.join("agent/a.py"), b"old")?;
        std::os::unix::fs::symlink(base.join("agent/a.py"), work.join("agent/link.py"))?;
        let result = repair_edits::collect(&work, &base);
        assert_eq!(
            result
                .get("rejected")
                .and_then(|value| value.get("link"))
                .and_then(Value::as_u64),
            Some(1)
        );
    }
    Ok(())
}

#[test]
fn directory_walk_caps_contract() -> TestResult {
    let temp = tempdir()?;
    let snapshot = temp.path().join("snapshot");
    fs::create_dir_all(&snapshot)?;
    fs::write(snapshot.join("keep.py"), b"keep")?;
    let targets = repair_sources::targets_value(&[SourceTarget {
        path: "catalog.py".to_owned(),
        parent: harness::sha256(b"old"),
        fix: harness::sha256(b"new"),
    }]);
    let deep = temp.path().join("deep");
    let mut nested = deep.clone();
    for _ in 0..=repair_sources::MAX_DIR_DEPTH {
        nested.push("d");
    }
    fs::create_dir_all(&nested)?;
    assert!(repair_sources::audit(&deep, &targets).is_err());
    let refused = repair_edits::collect(&deep, &snapshot);
    assert_eq!(
        refused
            .get("rejected")
            .and_then(|value| value.get("inventory"))
            .and_then(Value::as_u64),
        Some(1)
    );
    let oversized = temp.path().join("oversized");
    fs::create_dir_all(&oversized)?;
    let big = oversized.join("blob.bin");
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&big)?;
    file.set_len(repair_sources::MAX_TOTAL_BYTES + 1)?;
    drop(file);
    assert!(repair_sources::audit(&oversized, &targets).is_err());
    let refused = repair_edits::collect(&oversized, &snapshot);
    assert_eq!(
        refused
            .get("rejected")
            .and_then(|value| value.get("inventory"))
            .and_then(Value::as_u64),
        Some(1)
    );
    let crowded = temp.path().join("crowded");
    fs::create_dir_all(&crowded)?;
    for index in 0..=repair_sources::MAX_DIR_ENTRIES {
        fs::write(crowded.join(format!("f{index}")), b"")?;
    }
    assert!(repair_sources::audit(&crowded, &targets).is_err());
    let refused = repair_edits::collect(&crowded, &snapshot);
    assert_eq!(
        refused
            .get("rejected")
            .and_then(|value| value.get("inventory"))
            .and_then(Value::as_u64),
        Some(1)
    );
    Ok(())
}
