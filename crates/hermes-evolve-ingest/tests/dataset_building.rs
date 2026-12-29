//! Integration tests for dataset building, golden loading, leakage auditing,
//! diverse sampling, and external import coordination.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_ingest::IngestError;
use hermes_evolve_ingest::dataset_builder::{
    EvalDataset, EvalExample, GoldenDatasetLoader, MAX_DIVERSITY_ITEMS, MAX_JSON_RETRY_ATTEMPTS,
    MAX_JSON_SCAN_BYTES, MAX_NEAR_PAIR_COMPARISONS, MAX_NEAR_PAIRS, NEAR_DUPLICATE,
    SyntheticDatasetBuilder, VALID_DIFFICULTIES, audit_dataset, audit_leakage, case_references,
    cases_from_value, compare_sampling, dedupe_near_duplicates, diversity_report,
    extract_json_array, jaccard, leakage_errors, link_related, near_pairs, normalize_case,
    normalize_text, parse_synthetic_examples, repeated_tasks, select_diverse, split_examples,
    split_overlap_counts, task_vote_key, token_set,
};
use hermes_evolve_ingest::external_importers::{
    BuildOptions, ClaudeCodeImporter, CopilotImporter, FilterOptions, HermesSessionImporter,
    Importers, RelevanceFilter, RelevanceJudge, ScoringRequest, build_dataset_from_external,
    family_split, group_key, is_relevant_to_skill, load_skill_text, parse_scoring_json,
    partition_candidates, source_report,
};
use hermes_evolve_ingest::session_import::SessionMessage;
use serde_json::{Value, json};
use tempfile::tempdir;

const SKILL: &str = "---
name: github-code-review
description: Review pull requests and diffs for bugs, security issues and style.
version: 1.0
---
# Reviewing a pull request
Read the diff, check tests, flag security vulnerabilities and leave inline comments.
## Inline comments
Prefer concrete suggestions with line references.
";

struct StubJudge {
    seen: RefCell<Vec<String>>,
    relevant: Box<dyn Fn(&str) -> bool>,
}

impl StubJudge {
    fn new(relevant: impl Fn(&str) -> bool + 'static) -> Self {
        Self {
            seen: RefCell::new(Vec::new()),
            relevant: Box::new(relevant),
        }
    }

    fn seen(&self) -> Vec<String> {
        self.seen.borrow().clone()
    }
}

impl RelevanceJudge for StubJudge {
    fn score(&self, request: &ScoringRequest<'_>) -> Result<String, String> {
        self.seen.borrow_mut().push(request.user_message.to_owned());
        let ok = (self.relevant)(request.user_message);
        Ok(json!({
            "relevant": ok,
            "expected_behavior": "do it",
            "difficulty": "easy",
            "category": "c"
        })
        .to_string())
    }
}

struct FixedJudge(String);

impl RelevanceJudge for FixedJudge {
    fn score(&self, _request: &ScoringRequest<'_>) -> Result<String, String> {
        Ok(self.0.clone())
    }
}

struct FailingJudge;

impl RelevanceJudge for FailingJudge {
    fn score(&self, _request: &ScoringRequest<'_>) -> Result<String, String> {
        Err("timeout".to_owned())
    }
}

fn example(index: usize, group: &str) -> EvalExample {
    EvalExample::new(format!("task {index}"), "b")
        .with_source("hermes")
        .with_group(group)
}

fn write_history(path: &Path, count: usize) {
    let mut body = String::new();
    for index in 0..count {
        let line = json!({
            "display": format!("categorize these {index} messages into topics"),
            "timestamp": index,
            "project": concat!("/ho", "me/alice/proj"),
            "sessionId": format!("SECRET-SESSION-{index}")
        });
        body.push_str(&line.to_string());
        body.push('\n');
    }
    fs::write(path, body).unwrap();
}

// ── Example records, datasets and splitting ───────────────────────────────

#[test]
fn eval_example_roundtrip_and_golden_format() {
    let example = EvalExample::new("sort messages by topic", "group by theme, list topic names")
        .with_difficulty("medium")
        .with_category("categorize")
        .with_source("copilot")
        .with_group("g1")
        .with_case_id("c1")
        .with_skill("s1");
    let dict = example.to_dict();
    assert_eq!(dict["task_input"], json!("sort messages by topic"));
    assert_eq!(dict["source"], json!("copilot"));
    assert_eq!(dict["group"], json!("g1"));
    assert_eq!(dict["case_id"], json!("c1"));
    assert_eq!(dict["skill"], json!("s1"));
    assert_eq!(EvalExample::from_dict(&dict).unwrap(), example);

    let native = EvalExample::new("categorize these notes", "detect topics, group by theme")
        .with_difficulty("easy")
        .with_category("sorting")
        .with_source("claude-code");
    let native_dict = native.to_dict();
    let keys: HashSet<&str> = native_dict
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        HashSet::from([
            "task_input",
            "expected_behavior",
            "difficulty",
            "category",
            "source"
        ])
    );
    let restored = EvalExample::from_dict(&native_dict).unwrap();
    assert_eq!(restored.task_input, native.task_input);
    assert_eq!(restored.expected_behavior, native.expected_behavior);
    assert_eq!(restored.source, "claude-code");

    let minimal = json!({"task_input": "task", "expected_behavior": "rubric"});
    let defaulted = EvalExample::from_dict(&minimal).unwrap();
    assert_eq!(defaulted.difficulty, "medium");
    assert_eq!(defaulted.category, "general");
    assert_eq!(defaulted.source, "synthetic");
    assert_eq!(defaulted.group, "");

    assert!(EvalExample::from_dict(&json!(5)).is_err());
    assert!(EvalExample::from_dict(&json!({"task_input": "x"})).is_err());
}

#[test]
fn dataset_save_load_roundtrip_and_python_json_shape() {
    let temporary = tempdir().unwrap();
    let directory = temporary.path().join("dataset");
    let dataset = EvalDataset {
        train: vec![example(1, "g1")],
        val: vec![example(2, "g2")],
        holdout: vec![example(3, "g3")],
    };
    dataset.save(&directory).unwrap();
    assert!(directory.join("train.jsonl").exists());
    assert!(directory.join("val.jsonl").exists());
    assert!(directory.join("holdout.jsonl").exists());
    let loaded = EvalDataset::load(&directory).unwrap();
    assert_eq!(loaded, dataset);
    assert_eq!(loaded.all_examples().len(), 3);
    assert_eq!(loaded.split("train").unwrap().len(), 1);
    assert!(loaded.split("unknown").is_none());

    let unicode_dir = temporary.path().join("unicode");
    EvalDataset {
        train: vec![EvalExample::new("caf\u{e9}", "b")],
        ..EvalDataset::default()
    }
    .save(&unicode_dir)
    .unwrap();
    let line = fs::read_to_string(unicode_dir.join("train.jsonl")).unwrap();
    assert_eq!(
        line,
        "{\"task_input\": \"caf\\u00e9\", \"expected_behavior\": \"b\", \"difficulty\": \"medium\", \"category\": \"general\", \"source\": \"synthetic\"}\n"
    );

    let bad_dir = temporary.path().join("bad");
    fs::create_dir_all(&bad_dir).unwrap();
    fs::write(bad_dir.join("train.jsonl"), "{broken\n").unwrap();
    assert!(matches!(
        EvalDataset::load(&bad_dir),
        Err(IngestError::Json(_))
    ));
}

#[test]
fn split_examples_groups_never_straddle_and_hits_ratios() {
    let grouped: Vec<EvalExample> = (0..12)
        .map(|index| example(index, &format!("s{}", index % 4)))
        .collect();
    let dataset = split_examples(&grouped, 0.5, 0.25, 0);
    let mut where_by_group: HashMap<&str, HashSet<&str>> = HashMap::new();
    for (name, split) in [
        ("train", &dataset.train),
        ("val", &dataset.val),
        ("holdout", &dataset.holdout),
    ] {
        for item in split {
            where_by_group
                .entry(item.group.as_str())
                .or_default()
                .insert(name);
        }
    }
    assert!(where_by_group.values().all(|splits| splits.len() == 1));
    assert_ne!(
        dataset.train,
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );
    assert_ne!(
        dataset.val,
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );
    assert_ne!(
        dataset.holdout,
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );
    assert_eq!(
        split_examples(&grouped, 0.5, 0.25, 0).holdout,
        dataset.holdout
    );

    let ungrouped: Vec<EvalExample> = (0..20).map(|index| example(index, "")).collect();
    let split = split_examples(&ungrouped, 0.5, 0.25, 0);
    assert_eq!(
        (split.train.len(), split.val.len(), split.holdout.len()),
        (10, 5, 5)
    );
}

// ── Synthetic parsing and golden cases ────────────────────────────────────

#[test]
fn json_extraction_caps_scan_length_and_retries() {
    let huge_prose = format!(
        "{}[{{\"task_input\": \"a\", \"expected_behavior\": \"b\"}}]",
        "x".repeat(MAX_JSON_SCAN_BYTES)
    );
    assert!(extract_json_array(&huge_prose).is_none());
    assert!(extract_json_array(&"[".repeat(MAX_JSON_SCAN_BYTES + 8)).is_none());
    assert!(extract_json_array(&"{".repeat(MAX_JSON_SCAN_BYTES + 8)).is_none());

    let stray = format!(
        "{} {{\"test_cases\": [{{\"task_input\": \"a\", \"expected_behavior\": \"b\"}}]}}",
        "{".repeat(MAX_JSON_RETRY_ATTEMPTS)
    );
    assert!(extract_json_array(&stray).is_none());
    let within = format!(
        "{} {{\"test_cases\": [{{\"task_input\": \"a\", \"expected_behavior\": \"b\"}}]}}",
        "{".repeat(MAX_JSON_RETRY_ATTEMPTS - 1)
    );
    assert!(extract_json_array(&within).is_some());

    let scoring_stray = format!(
        "{} {{\"relevant\": true}}",
        "{".repeat(MAX_JSON_RETRY_ATTEMPTS)
    );
    assert!(parse_scoring_json(&scoring_stray).is_none());
    let scoring_within = format!(
        "{} {{\"relevant\": true}}",
        "{".repeat(MAX_JSON_RETRY_ATTEMPTS - 1)
    );
    assert_eq!(
        parse_scoring_json(&scoring_within).unwrap()["relevant"],
        json!(true)
    );
    assert!(parse_scoring_json(&"{".repeat(100_000)).is_none());
    let scoring_huge = format!("{} {{\"relevant\": true}}", "x".repeat(MAX_JSON_SCAN_BYTES));
    assert!(parse_scoring_json(&scoring_huge).is_none());
    let trailing = format!(
        "{{\"relevant\": true}}{}",
        "x".repeat(MAX_JSON_SCAN_BYTES * 2)
    );
    assert_eq!(
        parse_scoring_json(&trailing).unwrap()["relevant"],
        json!(true)
    );
}

#[test]
fn extract_json_array_handles_messy_output_and_precedence() {
    let messy = "Sure! Note {braces} here.\n```json\n{\"test_cases\": [{\"task_input\": \"a\", \"expected_behavior\": \"b\"}]}\n```";
    assert_eq!(
        extract_json_array(messy).unwrap(),
        vec![json!({"task_input": "a", "expected_behavior": "b"})]
    );
    let named = "{\"tags\": [\"a\", \"b\"], \"test_cases\": [{\"task_input\": \"x\", \"expected_behavior\": \"y\"}]}";
    assert_eq!(
        extract_json_array(named).unwrap(),
        vec![json!({"task_input": "x", "expected_behavior": "y"})]
    );
    assert_eq!(
        extract_json_array("{\"task_input\": \"x\", \"expected_behavior\": \"y\"}").unwrap(),
        vec![json!({"task_input": "x", "expected_behavior": "y"})]
    );
    let trailing = "```json\n[{\"task_input\": \"x\", \"expected_behavior\": \"y\"}]\n```\nCovered [easy] and [hard].";
    assert_eq!(
        extract_json_array(trailing).unwrap(),
        vec![json!({"task_input": "x", "expected_behavior": "y"})]
    );
    assert!(extract_json_array("{\"tags\": [\"a\"]}").is_none());
    assert!(extract_json_array("[Error] model refused").is_none());
    assert_eq!(extract_json_array("[]").unwrap(), Vec::<Value>::new());
    assert_eq!(
        cases_from_value(&json!([{"task_input": "x"}])).unwrap(),
        vec![json!({"task_input": "x"})]
    );
    assert!(cases_from_value(&json!(["tag"])).is_none());
}

#[test]
fn normalize_case_keeps_structured_rubric_fields() {
    let row = json!({
        "id": "c1",
        "skill": "s",
        "input": {"scenario": "disk full", "question": "severity?"},
        "expected": {"severity": "high", "must_include": ["free space"], "must_avoid": ["rm -rf /"]},
        "judge": {"criteria": ["names severity"]}
    });
    let example = normalize_case(&row, "row").unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&example.task_input).unwrap(),
        json!({"scenario": "disk full", "question": "severity?"})
    );
    for needle in [
        "severity: high",
        "Must include:",
        "free space",
        "Must avoid:",
        "rm -rf /",
        "Judge:",
        "Criteria:",
        "names severity",
    ] {
        assert!(
            example.expected_behavior.contains(needle),
            "missing {needle} in {}",
            example.expected_behavior
        );
    }
    assert_eq!(example.case_id, "c1");
    assert_eq!(example.skill, "s");
    assert_eq!(example.source, "golden");

    let category = normalize_case(
        &json!({"id": "i", "input": "x", "expected": {"category": "edge"}, "judge": "ok"}),
        "row",
    )
    .unwrap();
    assert_eq!(category.category, "edge");

    let list_rubric = normalize_case(
        &json!({"input": "x", "expected": ["a", "b"], "judge": "ok"}),
        "row",
    )
    .unwrap();
    assert_eq!(
        list_rubric.expected_behavior,
        "Expected:\n- a\n- b\n\nJudge: ok"
    );
}

#[test]
fn normalize_case_rejects_malformed_rows_and_preserves_exact_contracts() {
    let cases: [(Value, &str); 8] = [
        (json!({"expected": "x"}), "missing task_input"),
        (json!({"input": "x"}), "missing expected"),
        (json!({"input": "", "expected": "x"}), "missing task_input"),
        (json!({"input": "x", "expected": 5}), "expected must be"),
        (
            json!({"input": "x", "expected": "y", "difficulty": "extreme"}),
            "difficulty",
        ),
        (
            json!({"input": "x", "expected": "y", "category": 3}),
            "category must be a string",
        ),
        (
            json!({"input": "x", "expected": {"must_include": ["A"], "must_avoid": ["a"]}}),
            "contradict",
        ),
        (json!([1, 2]), "JSON object"),
    ];
    for (row, needle) in cases {
        let error = normalize_case(&row, "row").unwrap_err();
        assert!(
            matches!(&error, IngestError::GoldenCase(_)),
            "{error:?} for {row}"
        );
        assert!(
            error.to_string().contains(needle),
            "{error} missing {needle}"
        );
    }

    for (key, label) in [
        ("expected", "exact:17"),
        ("expected_behavior", "json:{\"limit\":17}"),
    ] {
        let mut map = serde_json::Map::new();
        map.insert("input".to_owned(), json!("Read the first lines"));
        map.insert(key.to_owned(), json!(format!("  {label}  ")));
        let row = Value::Object(map);
        for empty in [Value::Null, json!({}), json!([]), json!("  ")] {
            let mut with_judge = row.clone();
            with_judge
                .as_object_mut()
                .unwrap()
                .insert("judge".to_owned(), empty);
            assert_eq!(
                normalize_case(&with_judge, "row")
                    .unwrap()
                    .expected_behavior,
                label
            );
        }
        let mut conflicting = row;
        conflicting
            .as_object_mut()
            .unwrap()
            .insert("judge".to_owned(), json!({"criteria": ["Use prose"]}));
        let error = normalize_case(&conflicting, "cases:7").unwrap_err();
        let message = error.to_string();
        assert!(message.contains("cases:7:") && message.contains("judge"));
    }
}

#[test]
fn golden_renders_python_float_exponents_and_rejects_oversized_numbers() {
    let row = json!({
        "input": {"temperature": 1e-7, "budget": 1e16},
        "expected": "ok"
    });
    let example = normalize_case(&row, "row").unwrap();
    assert_eq!(
        example.task_input,
        "{\"temperature\": 1e-07, \"budget\": 1e+16}"
    );

    let temporary = tempdir().unwrap();
    let huge_int = temporary.path().join("huge_int.jsonl");
    fs::write(
        &huge_int,
        "{\"input\": {\"n\": 18446744073709551616}, \"expected\": \"ok\"}\n",
    )
    .unwrap();
    let error = GoldenDatasetLoader::read_examples(&huge_int, None, false).unwrap_err();
    assert!(matches!(error, IngestError::GoldenCase(_)));
    assert!(error.to_string().contains("64-bit"));

    let overflow = temporary.path().join("overflow.jsonl");
    fs::write(
        &overflow,
        "{\"input\": {\"n\": 1e400}, \"expected\": \"ok\"}\n",
    )
    .unwrap();
    let error = GoldenDatasetLoader::read_examples(&overflow, None, false).unwrap_err();
    assert!(matches!(error, IngestError::GoldenCase(_)));
    assert!(error.to_string().contains("not finite"));
}

#[test]
fn golden_loader_reports_file_line_duplicates_skill_and_json_errors() {
    let temporary = tempdir().unwrap();
    let file = temporary.path().join("golden.jsonl");
    fs::write(
        &file,
        "{\"id\": \"a1\", \"input\": \"x\", \"expected\": \"y\"}\n\n{\"id\": \"a1\", \"input\": \"z\", \"expected\": \"y\"}\n",
    )
    .unwrap();
    let error = GoldenDatasetLoader::load(temporary.path(), None, 0, true).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("golden.jsonl:3: duplicate id 'a1'"),
        "{message}"
    );
    assert!(message.contains("first on line 1"));

    fs::write(
        &file,
        "{\"id\": \"a1\", \"skill\": \"other\", \"input\": \"x\", \"expected\": \"y\"}\n",
    )
    .unwrap();
    let error = GoldenDatasetLoader::load(temporary.path(), Some("mine"), 0, true).unwrap_err();
    assert!(error.to_string().contains("not 'mine'"));

    fs::write(&file, "{not json\n").unwrap();
    let error = GoldenDatasetLoader::load(&file, None, 0, true).unwrap_err();
    assert!(error.to_string().contains(":1: invalid JSON"));

    let empty = temporary.path().join("empty");
    fs::create_dir_all(&empty).unwrap();
    fs::write(empty.join("golden.jsonl"), "\n").unwrap();
    let error = GoldenDatasetLoader::load(&empty, None, 0, true).unwrap_err();
    assert!(error.to_string().contains("no cases"));

    let missing = temporary.path().join("missing");
    assert!(matches!(
        GoldenDatasetLoader::load(&missing, None, 0, true),
        Err(IngestError::FileNotFound(_))
    ));
}

#[test]
fn presplit_leaks_are_rejected_and_clean_presplit_loads() {
    let temporary = tempdir().unwrap();
    let leak_dir = temporary.path().join("leak");
    EvalDataset {
        train: vec![EvalExample::new("same question", "b").with_source("golden")],
        val: vec![EvalExample::new("other", "b").with_source("golden")],
        holdout: vec![EvalExample::new("same  QUESTION", "b").with_source("golden")],
    }
    .save(&leak_dir)
    .unwrap();
    let error = GoldenDatasetLoader::load(&leak_dir, None, 0, true).unwrap_err();
    assert!(error.to_string().contains("duplicate_input"), "{error}");
    let lenient = GoldenDatasetLoader::load(&leak_dir, None, 0, false).unwrap();
    assert_eq!(lenient.all_examples().len(), 3);

    let clean_dir = temporary.path().join("clean");
    EvalDataset {
        train: vec![EvalExample::new("one", "b")],
        val: vec![EvalExample::new("two", "b")],
        holdout: vec![EvalExample::new("three", "b")],
    }
    .save(&clean_dir)
    .unwrap();
    assert_eq!(
        GoldenDatasetLoader::load(&clean_dir, None, 0, true)
            .unwrap()
            .all_examples()
            .len(),
        3
    );

    let reference_dir = temporary.path().join("reference");
    let rule = EvalExample::new("original rule", "b")
        .with_source("golden")
        .with_case_id("R-0007");
    let review = EvalExample::new("review outcome for R-0007", "b")
        .with_source("golden")
        .with_case_id("R-0008");
    let control = EvalExample::new("ignore R-0007-extra and XR-0008", "b").with_source("golden");
    EvalDataset {
        train: vec![rule.clone()],
        val: vec![control.clone()],
        holdout: vec![review.clone()],
    }
    .save(&reference_dir)
    .unwrap();
    let error = GoldenDatasetLoader::load(&reference_dir, None, 0, true).unwrap_err();
    assert!(error.to_string().contains("case_reference"), "{error}");

    let linked_dir = temporary.path().join("linked");
    EvalDataset {
        train: vec![control],
        val: vec![EvalExample::new("other", "b").with_source("golden")],
        holdout: vec![rule, review],
    }
    .save(&linked_dir)
    .unwrap();
    let loaded = GoldenDatasetLoader::load(&linked_dir, None, 0, true).unwrap();
    assert_eq!(loaded.holdout.len(), 2);
    assert_ne!(loaded.holdout[0].group, "");
    assert_eq!(loaded.holdout[0].group, loaded.holdout[1].group);
    assert_eq!(loaded.train[0].group, "");
}

// ── Packaged suites ───────────────────────────────────────────────────────

#[test]
fn packaged_suites_load_split_and_stay_disjoint() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden");
    let suites = [
        ("research-bot", 30),
        ("ops-bot", 27),
        ("knowledge-bot", 30),
        ("intel-bot", 27),
    ];
    for (skill, count) in suites {
        let path = root.join(skill);
        let dataset = GoldenDatasetLoader::load(&path, Some(skill), 0, true).unwrap();
        assert_eq!(dataset.all_examples().len(), count, "{skill}");
        assert!(!dataset.train.is_empty(), "{skill}");
        assert!(!dataset.val.is_empty(), "{skill}");
        assert!(!dataset.holdout.is_empty(), "{skill}");
        assert!(
            dataset
                .all_examples()
                .iter()
                .all(|example| example.skill == skill && !example.case_id.is_empty())
        );
        assert!(
            audit_leakage(&dataset, NEAR_DUPLICATE).unwrap().is_empty(),
            "{skill}"
        );
        let all = dataset.all_examples();
        let ids: HashSet<&str> = all.iter().map(|example| example.case_id.as_str()).collect();
        assert_eq!(ids.len(), count, "{skill}");
    }

    let knowledge = GoldenDatasetLoader::load(&root.join("knowledge-bot"), None, 0, true).unwrap();
    let mut where_by_id: HashMap<String, &str> = HashMap::new();
    for (split, rows) in [
        ("train", &knowledge.train),
        ("val", &knowledge.val),
        ("holdout", &knowledge.holdout),
    ] {
        for example in rows {
            where_by_id.insert(example.case_id.clone(), split);
        }
    }
    let mut linked = 0usize;
    for example in knowledge.all_examples() {
        if !example.case_id.starts_with("KB-DR-") {
            continue;
        }
        let input: Value = serde_json::from_str(&example.task_input).unwrap();
        if let Some(Value::Array(criteria)) = input.get("criteria_used") {
            for reference in criteria {
                let reference = reference.as_str().unwrap();
                assert_eq!(where_by_id[reference], where_by_id[&example.case_id]);
                linked += 1;
            }
        }
    }
    assert_eq!(linked, 9);
}

// ── Similarity, leakage, and diversity ────────────────────────────────────

#[test]
fn near_pairs_matches_exhaustive_jaccard() {
    let mut sets: Vec<BTreeSet<String>> = (0..40)
        .map(|mask| {
            (0..7)
                .filter(|item| mask & (1 << item) != 0)
                .map(|item| item.to_string())
                .collect()
        })
        .collect();
    let repeated: Vec<BTreeSet<String>> = sets[..4].to_vec();
    sets.extend(repeated);
    for threshold in [0.0, 1.0 / 3.0, 0.5, 0.8, 0.9, 1.0] {
        let mut expected = Vec::new();
        for (i, current) in sets.iter().enumerate() {
            for (j, previous) in sets[..i].iter().enumerate() {
                let score = jaccard(previous, current);
                if score >= threshold {
                    expected.push((j, i, score));
                }
            }
        }
        let actual = near_pairs(&sets, threshold).unwrap();
        let actual: Vec<(usize, usize, f64)> = actual
            .into_iter()
            .map(|pair| (pair.left, pair.right, pair.similarity))
            .collect();
        assert_eq!(actual, expected, "threshold {threshold}");
    }
    assert!(near_pairs(&sets, -0.1).is_err());
    assert!(near_pairs(&sets, 1.1).is_err());
    assert!(near_pairs(&sets, f64::NAN).is_err());
}

#[test]
fn near_pairs_caps_comparisons_and_results() {
    assert_eq!(MAX_NEAR_PAIRS, 250_000);
    assert_eq!(MAX_NEAR_PAIR_COMPARISONS, 2_000_000);
    let cluster: Vec<BTreeSet<String>> = (0..46)
        .map(|_| BTreeSet::from(["alpha".to_owned()]))
        .collect();
    assert_eq!(
        near_pairs(&cluster, NEAR_DUPLICATE).unwrap().len(),
        46 * 45 / 2
    );

    let identical: Vec<BTreeSet<String>> = (0..800)
        .map(|_| BTreeSet::from(["alpha".to_owned()]))
        .collect();
    let error = near_pairs(&identical, NEAR_DUPLICATE).unwrap_err();
    assert!(matches!(error, IngestError::Validation(_)));
    assert!(error.to_string().contains("near-pair result"));

    let disjoint_shaded: Vec<BTreeSet<String>> = (0..2005)
        .map(|index| BTreeSet::from(["common".to_owned(), format!("u{index}")]))
        .collect();
    let error = near_pairs(&disjoint_shaded, 0.5).unwrap_err();
    assert!(matches!(error, IngestError::Validation(_)));
    assert!(error.to_string().contains("near-pair comparison"));
}

#[test]
fn similarity_and_diversity_caps_fail_closed() {
    let many: Vec<EvalExample> = (0..=MAX_DIVERSITY_ITEMS)
        .map(|index| general_example(&format!("w{index}"), "golden"))
        .collect();
    let error = diversity_report(&many).unwrap_err();
    assert!(matches!(error, IngestError::Validation(_)));
    let error = dedupe_near_duplicates(&many, NEAR_DUPLICATE).unwrap_err();
    assert!(matches!(error, IngestError::Validation(_)));
}

fn general_example(text: &str, source: &str) -> EvalExample {
    EvalExample::new(text, "b").with_source(source)
}

#[test]
fn duplicates_and_case_references_are_linked_before_splitting() {
    let mut rows: Vec<EvalExample> = (0..12)
        .map(|index| {
            general_example(
                &format!("distinct topic number {index} about item{index}"),
                "golden",
            )
        })
        .collect();
    rows.push(general_example(
        "Distinct topic NUMBER 3, about item3!",
        "golden",
    ));
    rows.push(general_example("review outcome for rule R-0007", "golden").with_case_id("R-0099"));
    rows.push(general_example("rule body", "golden").with_case_id("R-0007"));
    let linked = link_related(&rows, Some(NEAR_DUPLICATE)).unwrap();
    assert_ne!(linked[3].group, "");
    assert_eq!(linked[3].group, linked[12].group);
    assert_eq!(linked[13].group, linked[14].group);
    assert_eq!(linked[0].group, "");
    for seed in 0..20 {
        let split = split_examples(&linked, 0.5, 0.25, seed);
        assert!(
            leakage_errors(&audit_leakage(&split, NEAR_DUPLICATE).unwrap()).is_empty(),
            "seed {seed}"
        );
    }
}

#[test]
fn unlinked_split_would_leak_and_linking_prevents_it() {
    let mut rows: Vec<EvalExample> = (0..10)
        .map(|index| general_example(&format!("case {index} alpha{index}"), "golden"))
        .collect();
    rows.push(general_example("case 0 alpha0", "golden"));
    let mut leaked = false;
    for seed in 0..20 {
        let split = split_examples(&rows, 0.5, 0.25, seed);
        if !leakage_errors(&audit_leakage(&split, NEAR_DUPLICATE).unwrap()).is_empty() {
            leaked = true;
            break;
        }
    }
    assert!(leaked);
    let linked = link_related(&rows, Some(NEAR_DUPLICATE)).unwrap();
    for seed in 0..20 {
        let split = split_examples(&linked, 0.5, 0.25, seed);
        assert_eq!(
            leakage_errors(&audit_leakage(&split, NEAR_DUPLICATE).unwrap()),
            [] as [hermes_evolve_ingest::dataset_builder::LeakageFinding; 0]
        );
    }
}

#[test]
fn near_duplicates_are_warnings_and_prefix_join_scales() {
    let text = (0..20)
        .map(|index| format!("w{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let dataset = EvalDataset {
        train: vec![general_example(&text, "golden")],
        val: Vec::new(),
        holdout: vec![general_example(&format!("{text} extra"), "golden")],
    };
    let findings = audit_leakage(&dataset, NEAR_DUPLICATE).unwrap();
    assert_eq!(
        findings
            .iter()
            .map(|finding| finding.kind.as_str())
            .collect::<Vec<_>>(),
        vec!["near_duplicate"]
    );
    assert_eq!(
        leakage_errors(&findings),
        [] as [hermes_evolve_ingest::dataset_builder::LeakageFinding; 0]
    );

    let base = (0..9)
        .map(|index| format!("word{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut rows = vec![general_example(&base, "golden")];
    rows.extend((0..2999).map(|index| example(index, "")));
    rows.push(general_example(&format!("{base} more"), "golden"));
    let findings = audit_leakage(
        &EvalDataset {
            train: rows[..rows.len() - 1].to_vec(),
            holdout: rows[rows.len() - 1..].to_vec(),
            ..EvalDataset::default()
        },
        NEAR_DUPLICATE,
    )
    .unwrap();
    assert_eq!(
        findings
            .iter()
            .map(|finding| finding.similarity)
            .collect::<Vec<_>>(),
        vec![Some(0.9)]
    );
    let linked = link_related(&rows, Some(NEAR_DUPLICATE)).unwrap();
    assert_ne!(linked[0].group, "");
    assert_eq!(linked[0].group, linked[linked.len() - 1].group);
}

#[test]
fn audit_locates_leaks_without_echoing_task_text() {
    let text = format!(
        "privatecanary {}",
        (0..20)
            .map(|index| format!("w{index}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let dataset = EvalDataset {
        train: vec![
            general_example("unrelated", "golden"),
            general_example(&text, "golden"),
        ],
        holdout: vec![general_example(&text, "golden")],
        ..EvalDataset::default()
    };
    let findings = audit_leakage(&dataset, NEAR_DUPLICATE).unwrap();
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].kind, "duplicate_input");
    assert!(findings[0].key.contains("train:2"));
    assert!(findings[0].key.contains("holdout:1"));
    assert!(!findings[0].to_dict().to_string().contains("privatecanary"));

    let near_dataset = EvalDataset {
        train: vec![general_example(&text, "golden")],
        holdout: vec![general_example(&format!("{text} extra"), "golden")],
        ..EvalDataset::default()
    };
    let near = audit_leakage(&near_dataset, NEAR_DUPLICATE).unwrap();
    assert_eq!(near.len(), 1);
    assert_eq!(near[0].kind, "near_duplicate");
    assert!(near[0].key.contains("train:1"));
    assert!(near[0].key.contains("holdout:1"));
}

#[test]
fn audit_report_flags_repeated_votes_and_punctuation_variants() {
    let dataset = EvalDataset {
        train: vec![
            general_example("Private result from Stra\u{df}e!", "golden"),
            general_example("PRIVATE result from STRASSE", "golden"),
        ],
        ..EvalDataset::default()
    };
    let report = audit_dataset(&dataset).unwrap();
    assert!(!report.ok);
    assert_eq!(report.repeated_tasks.len(), 1);
    let repeated = &report.repeated_tasks[0];
    assert_eq!(repeated.first_split, "train");
    assert_eq!(repeated.first, 1);
    assert_eq!(repeated.split, "train");
    assert_eq!(repeated.repeat, 2);
    let rendered = report.to_dict().to_string();
    assert!(!rendered.to_lowercase().contains("private"));

    let punctuation = EvalDataset {
        train: vec![
            general_example("!", "golden"),
            general_example("?", "golden"),
            general_example("!", "golden"),
        ],
        ..EvalDataset::default()
    };
    let repeats = repeated_tasks(&punctuation);
    assert_eq!(repeats.len(), 1);
    assert_eq!(task_vote_key("!"), "!");
    assert_eq!(normalize_text("Hello, world!"), "hello world");
    assert_eq!(
        token_set("Hello, world!"),
        BTreeSet::from(["hello".to_owned(), "world".to_owned()])
    );
}

#[test]
fn unicode_casefold_matches_python_task_identity() {
    assert_eq!(task_vote_key("\u{0149}"), "\u{02bc}n");
    assert_eq!(task_vote_key("\u{0149}"), task_vote_key("\u{02bc}N"));
    assert_eq!(task_vote_key("Stra\u{df}e"), "strasse");
    assert_eq!(
        task_vote_key("\u{130}stanbul"),
        task_vote_key("i\u{307}stanbul")
    );
    assert_eq!(task_vote_key("\u{1f80}"), "\u{1f00}\u{3b9}");
    assert_eq!(task_vote_key("\u{13a0}"), "\u{13a0}");
    assert_eq!(task_vote_key("\u{ab70}"), "\u{13a0}");
    let dataset = EvalDataset {
        train: vec![
            general_example("\u{0149}", "golden"),
            general_example("\u{02bc}N", "golden"),
        ],
        ..EvalDataset::default()
    };
    let repeats = repeated_tasks(&dataset);
    assert_eq!(repeats.len(), 1);
}

#[test]
fn dedupe_diversity_and_select_diverse_are_deterministic() {
    let base = (0..20)
        .map(|index| format!("w{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let rows = vec![
        general_example(&base, "golden"),
        general_example(&format!("{base} w0"), "golden"),
        general_example("something else entirely", "golden"),
    ];
    let deduped = dedupe_near_duplicates(&rows, NEAR_DUPLICATE).unwrap();
    assert_eq!(deduped.len(), 2);
    assert_eq!(deduped[0], rows[0]);
    assert_eq!(deduped[1], rows[2]);
    assert_eq!(diversity_report(&rows).unwrap().near_duplicate_pairs, 1);

    let mut pool: Vec<EvalExample> = (0..40)
        .map(|index| {
            EvalExample::new(
                format!("summarize the quarterly report section {index} briefly"),
                "b",
            )
            .with_category("summary")
        })
        .collect();
    for category in ["debug", "plan", "refuse", "translate"] {
        for index in 0..3 {
            pool.push(
                EvalExample::new(
                    format!("{category} task {index} unique words {category}{index} variant"),
                    "b",
                )
                .with_category(category),
            );
        }
    }
    assert_eq!(select_diverse(&pool, 0, 0), Vec::<EvalExample>::new());
    assert_eq!(
        select_diverse(&[] as &[EvalExample], 3, 0),
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );
    assert_eq!(select_diverse(&pool, 1000, 0).len(), pool.len());
    assert_eq!(select_diverse(&pool, 10, 3), select_diverse(&pool, 10, 3));
    let report = compare_sampling(&pool, 10, 20).unwrap();
    assert_eq!(report.k, 10);
    assert_eq!(report.trials, 20);
    assert_eq!(report.pool, pool.len());
    assert_eq!(report.diverse.categories, 5.0);
    assert!(report.diverse.categories >= report.random.categories);
    assert!(report.diverse.category_entropy >= report.random.category_entropy);
    assert!(matches!(
        compare_sampling(&pool, 10, 0),
        Err(IngestError::Validation(_))
    ));
}

#[test]
fn split_overlap_counts_and_hard_only_audit() {
    let base = (0..20)
        .map(|index| format!("w{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let dataset = EvalDataset {
        train: vec![
            general_example(&base, "golden"),
            general_example("unique train row", "golden"),
        ],
        val: vec![general_example(&format!("{base} extra"), "golden")],
        holdout: vec![general_example(&base, "golden")],
    };
    let counts = split_overlap_counts(&dataset).unwrap();
    assert_eq!(counts["train/val"], 1);
    assert_eq!(counts["train/holdout"], 0);
    assert_eq!(counts["val/holdout"], 1);

    let hard = audit_leakage(&dataset, None).unwrap();
    assert!(hard.iter().any(|finding| finding.kind == "duplicate_input"));
    assert!(hard.iter().all(|finding| finding.kind != "near_duplicate"));
    let full = audit_leakage(&dataset, NEAR_DUPLICATE).unwrap();
    assert_eq!(
        full.iter()
            .filter(|finding| finding.kind == "near_duplicate")
            .count(),
        2
    );
}

#[test]
fn compare_sampling_reuses_pairs_only_within_one_comparison() {
    let mut pool: Vec<EvalExample> = (0..12)
        .map(|index| EvalExample::new(format!("task{index} unique{index}"), "b").with_category("c"))
        .collect();
    let first = compare_sampling(&pool, 12, 10).unwrap();
    for arm in [&first.diverse, &first.random] {
        assert!(arm.near_duplicate_pairs.abs() < f64::EPSILON);
    }
    pool[1].task_input = pool[0].task_input.clone();
    let second = compare_sampling(&pool, 12, 10).unwrap();
    for arm in [&second.diverse, &second.random] {
        assert!((arm.near_duplicate_pairs - 1.0).abs() < f64::EPSILON);
    }
}

#[test]
fn synthetic_parse_failures_use_a_distinct_error() {
    let builder = SyntheticDatasetBuilder::new(EvolutionConfig::default());
    let error = builder
        .generate_from_output("UNTRUSTED-MODEL-PREVIEW")
        .unwrap_err();
    assert!(matches!(&error, IngestError::SyntheticDataset(_)));
    assert!(!error.to_string().contains("UNTRUSTED-MODEL-PREVIEW"));
}

#[test]
fn budgeted_relevance_parse_failure_stops_the_run() {
    struct BudgetedJudge;

    impl RelevanceJudge for BudgetedJudge {
        fn score(&self, _request: &ScoringRequest<'_>) -> Result<String, String> {
            Ok("I cannot determine relevance right now".to_owned())
        }

        fn records_budget_failures(&self) -> bool {
            true
        }
    }

    let mut filter = RelevanceFilter::new("stub");
    let error = filter
        .filter_and_score(
            &BudgetedJudge,
            &[SessionMessage::new(
                "hermes",
                "sort these messages by topic please",
            )],
            "categorize",
            "Sort text into topics.",
            &FilterOptions::new(10),
        )
        .unwrap_err();
    assert!(matches!(error, IngestError::RelevanceScore(_)));
}

#[test]
fn link_related_merges_mixed_source_component_with_late_explicit_group() {
    let examples = vec![
        general_example("same prompt", "a"),
        general_example("same prompt", "b").with_group("B"),
        general_example("other", "b").with_group("B"),
    ];
    let linked = link_related(&examples, Some(NEAR_DUPLICATE)).unwrap();
    let groups: HashSet<&str> = linked.iter().map(|item| item.group.as_str()).collect();
    assert_eq!(groups.len(), 1);
    assert_eq!(split_examples(&linked, 0.5, 0.25, 0).train.len(), 3);
}

// ── Synthetic builder ─────────────────────────────────────────────────────

#[test]
fn synthetic_builder_parses_dedupes_and_splits() {
    let base = (0..20)
        .map(|index| format!("w{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let payload = json!({
        "tags": ["x"],
        "test_cases": [
            {"task_input": base.clone(), "expected_behavior": "r", "difficulty": "HARD", "category": "a"},
            {"task_input": format!("{base} w1"), "expected_behavior": "r"},
            {"task_input": "other one", "expected_behavior": "r", "difficulty": 3},
            null,
            {"task_input": "third", "expected_behavior": "r"}
        ]
    })
    .to_string();
    let builder = SyntheticDatasetBuilder::new(EvolutionConfig::default());
    let dataset = builder.generate_from_output(&payload).unwrap();
    let mut examples = dataset.all_examples();
    examples.sort_by(|left, right| left.task_input.cmp(&right.task_input));
    assert_eq!(
        examples
            .iter()
            .map(|example| example.task_input.as_str())
            .collect::<Vec<_>>(),
        vec!["other one", "third", base.as_str()]
    );
    let difficulties: HashMap<&str, &str> = examples
        .iter()
        .map(|example| (example.task_input.as_str(), example.difficulty.as_str()))
        .collect();
    assert_eq!(difficulties[base.as_str()], "hard");
    assert_eq!(difficulties["other one"], "medium");
    assert!(VALID_DIFFICULTIES.contains(&"hard"));

    let generated = builder
        .generate("skill text", "skill", Some(1), |artifact, kind, count| {
            assert_eq!(artifact, "skill text");
            assert_eq!(kind, "skill");
            assert_eq!(count, 1);
            Ok(payload.clone())
        })
        .unwrap();
    assert_eq!(generated.all_examples().len(), 3);

    assert!(matches!(
        parse_synthetic_examples("[Error] no"),
        Err(IngestError::Validation(_))
    ));
    assert!(matches!(
        parse_synthetic_examples("[{\"task_input\": \"x\"}]"),
        Err(IngestError::Validation(_))
    ));
}

// ── Filter validation and partitioning ────────────────────────────────────

#[test]
fn filter_validation_and_cap_respected() {
    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let error = filter
        .filter_and_score(
            &judge,
            &[SessionMessage::new("x", "task")],
            "github-code-review",
            SKILL,
            &FilterOptions::new(0),
        )
        .unwrap_err();
    assert!(error.to_string().contains("max_examples must be positive"));

    let messages: Vec<SessionMessage> = (0..20)
        .map(|index| {
            SessionMessage::new(
                "hermes",
                format!("categorize message number {index} into topics"),
            )
        })
        .collect();
    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let examples = filter
        .filter_and_score(
            &judge,
            &messages,
            "categorize",
            "Sort text into topics. Categorize content.",
            &FilterOptions::new(3),
        )
        .unwrap();
    assert_eq!(examples.len(), 3);

    let malformed = FixedJudge("I cannot determine relevance right now".to_owned());
    let mut filter = RelevanceFilter::new("stub");
    let malformed_err = filter
        .filter_and_score(
            &malformed,
            &[SessionMessage::new(
                "hermes",
                "sort these messages by topic please",
            )],
            "categorize",
            "Sort text into topics.",
            &FilterOptions::new(10),
        )
        .unwrap_err();
    assert!(
        matches!(
            malformed_err,
            hermes_evolve_ingest::IngestError::RelevanceScore(_)
        ),
        "malformed relevance JSON must fail closed, got {malformed_err:?}"
    );

    let mut filter = RelevanceFilter::new("stub");
    let failing_err = filter
        .filter_and_score(
            &FailingJudge,
            &[SessionMessage::new(
                "hermes",
                "sort these messages by topic please",
            )],
            "categorize",
            "Sort text into topics.",
            &FilterOptions::new(10),
        )
        .unwrap_err();
    assert!(
        matches!(
            failing_err,
            hermes_evolve_ingest::IngestError::RelevanceScore(_)
        ),
        "relevance judge error must propagate fail-closed, got {failing_err:?}"
    );
}

#[test]
fn validation_integration_normalizes_and_drops_bad_judge_outputs() {
    let empty_expected = FixedJudge(
        json!({"relevant": true, "expected_behavior": "", "difficulty": "easy", "category": "sorting"})
            .to_string(),
    );
    let mut filter = RelevanceFilter::new("stub");
    assert_eq!(
        filter
            .filter_and_score(
                &empty_expected,
                &[SessionMessage::new(
                    "claude-code",
                    "sort these messages by topic"
                )],
                "categorize",
                "Sort text into topics. Categorize content.",
                &FilterOptions::new(10),
            )
            .unwrap(),
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );

    let invalid_difficulty = FixedJudge(
        json!({"relevant": true, "expected_behavior": "group", "difficulty": "ultra-hard", "category": "sorting"})
            .to_string(),
    );
    let mut filter = RelevanceFilter::new("stub");
    let examples = filter
        .filter_and_score(
            &invalid_difficulty,
            &[SessionMessage::new(
                "claude-code",
                "sort these messages by topic",
            )],
            "categorize",
            "Sort text into topics. Categorize content.",
            &FilterOptions::new(10),
        )
        .unwrap();
    assert_eq!(examples.len(), 1);
    assert_eq!(examples[0].difficulty, "medium");

    let strings = [
        json!({"relevant": true, "expected_behavior": "test", "difficulty": "easy", "category": "test"}).to_string(),
    ];
    let judge = FixedJudge(strings[0].clone());
    let messages = vec![
        SessionMessage::new("", "categorize emails"),
        SessionMessage::new("claude-code", "categorize emails"),
    ];
    let mut filter = RelevanceFilter::new("stub");
    let examples = filter
        .filter_and_score(
            &judge,
            &messages,
            "categorize",
            "Sort text into topics. Categorize content.",
            &FilterOptions::new(10),
        )
        .unwrap();
    assert_eq!(examples.len(), 1);
    assert_eq!(examples[0].source, "claude-code");
}

#[test]
fn fixed_partitions_isolate_caps_and_quarantine_duplicates() {
    let examples: Vec<SessionMessage> = (0..120)
        .map(|index| {
            SessionMessage::new("hermes", format!("github code review diff number {index}"))
                .with_session_id(format!("s{index}"))
        })
        .collect();
    let mut by_split: HashMap<&str, &SessionMessage> = HashMap::new();
    for message in &examples {
        by_split
            .entry(family_split(&group_key(message)))
            .or_insert(message);
    }
    let left = by_split["train"];
    let right = by_split["holdout"];
    let duplicate_rows = vec![
        SessionMessage::new("hermes", "review changes from a@example.org")
            .with_session_id(left.session_id.clone().unwrap_or_default()),
        SessionMessage::new("hermes", "review changes from b@example.org")
            .with_session_id(right.session_id.clone().unwrap_or_default()),
    ];
    let partitions = partition_candidates(&duplicate_rows);
    assert_eq!(
        partitions.train,
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );
    assert_eq!(
        partitions.val,
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );
    assert_eq!(
        partitions.holdout,
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );

    let judge = StubJudge::new(|_| false);
    let mut filter = RelevanceFilter::new("stub");
    let options = FilterOptions::new(8).with_partitioned(true);
    filter
        .filter_and_score(&judge, &examples, "github-code-review", SKILL, &options)
        .unwrap();
    let seen = judge.seen();
    assert_eq!(seen.len(), 24);

    let train: Vec<SessionMessage> = examples
        .iter()
        .filter(|message| family_split(&group_key(message)) == "train")
        .cloned()
        .collect();
    let judge = StubJudge::new(|_| false);
    let mut filter = RelevanceFilter::new("stub");
    filter
        .filter_and_score(&judge, &train, "github-code-review", SKILL, &options)
        .unwrap();
    let train_only = judge.seen();
    assert_eq!(&seen[..train_only.len()], train_only.as_slice());
    assert_eq!(train_only.len(), 12);
}

#[test]
fn judge_rejections_cannot_reassign_surviving_families() {
    let messages: Vec<SessionMessage> = (0..40)
        .map(|index| {
            SessionMessage::new("hermes", format!("github code review diff number {index}"))
                .with_session_id(format!("s{index}"))
        })
        .collect();
    let collect = |reject_mod_three: bool| -> HashMap<String, &'static str> {
        let judge = StubJudge::new(move |task: &str| {
            if !reject_mod_three {
                return true;
            }
            let last = task.split_whitespace().last().unwrap_or("");
            last.parse::<usize>().map_or(true, |value| value % 3 != 0)
        });
        let mut filter = RelevanceFilter::new("stub");
        let options = FilterOptions::new(80).with_partitioned(true);
        let examples = filter
            .filter_and_score(&judge, &messages, "github-code-review", SKILL, &options)
            .unwrap();
        let mut mapping = HashMap::new();
        for example in &examples {
            mapping.insert(example.group.clone(), family_split(&example.group));
        }
        mapping
    };
    let baseline = collect(false);
    let reduced = collect(true);
    assert_eq!(baseline.len(), 40);
    assert_eq!(reduced.len(), 26);
    for (group, split) in &reduced {
        assert_eq!(baseline.get(group), Some(split));
    }
}

#[test]
fn import_uses_optimizer_vote_identity_before_judging() {
    let rows: Vec<SessionMessage> = (0..40)
        .map(|index| {
            SessionMessage::new("hermes", "Review GitHub code!")
                .with_session_id(format!("s{index}"))
        })
        .collect();
    let mut by_split: HashMap<&str, &SessionMessage> = HashMap::new();
    for row in &rows {
        by_split.entry(family_split(&group_key(row))).or_insert(row);
    }
    let train = by_split["train"];
    let mut variant = by_split["holdout"].clone();
    variant.task_input = "REVIEW github code?".to_owned();
    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let options = FilterOptions::new(50).with_partitioned(true);
    let examples = filter
        .filter_and_score(
            &judge,
            &[train.clone(), variant.clone()],
            "github-code-review",
            SKILL,
            &options,
        )
        .unwrap();
    assert_eq!(
        examples,
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );
    assert_eq!(judge.seen(), [] as [std::string::String; 0]);

    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let mut same_split = variant;
    same_split.session_id = train.session_id.clone();
    let examples = filter
        .filter_and_score(
            &judge,
            &[train.clone(), same_split],
            "github-code-review",
            SKILL,
            &options,
        )
        .unwrap();
    assert_eq!(judge.seen().len(), 1);
    assert_eq!(examples.len(), 1);
}

// ── Orchestration, provenance, source report and skills ───────────────────

#[test]
fn build_dataset_from_external_end_to_end_with_provenance() {
    let temporary = tempdir().unwrap();
    let history = temporary.path().join("history.jsonl");
    write_history(&history, 20);
    let projects = temporary.path().join("projects");
    let copilot = temporary.path().join("copilot");
    let missing_db = temporary.path().join("missing-state.db");
    let missing_sessions = temporary.path().join("missing-sessions");
    let importers = Importers {
        claude_code: ClaudeCodeImporter::new(&history, &projects),
        copilot: CopilotImporter::new(&copilot),
        hermes: HermesSessionImporter::new()
            .with_state_db(&missing_db)
            .with_session_dir(&missing_sessions),
    };
    let judge = StubJudge::new(|_| true);
    let sources = vec!["claude-code".to_owned()];
    let output = temporary.path().join("dataset");
    let options = BuildOptions {
        skill_name: "categorize",
        skill_text: "Sort text into topics. Categorize content.",
        sources: &sources,
        output_path: &output,
        model: "stub",
        max_examples: 80,
        claude_projects: false,
        write_provenance: true,
        score_saved_task: false,
    };
    let dataset = build_dataset_from_external(&importers, &options, &judge).unwrap();
    assert_eq!(dataset.all_examples().len(), 20);
    assert!(output.join("train.jsonl").exists());
    assert!(output.join("val.jsonl").exists());
    assert!(output.join("holdout.jsonl").exists());
    assert!(output.join("provenance.jsonl").exists());

    let provenance = fs::read_to_string(output.join("provenance.jsonl")).unwrap();
    let lines: Vec<&str> = provenance.lines().collect();
    assert_eq!(lines.len(), 20);
    let first: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(first["extraction_reason"], json!("heuristic"));
    assert_eq!(first["has_response"], json!(false));
    assert_eq!(first["rubric_source"], json!("model_generated"));
    assert!(first["project"].as_str().unwrap().starts_with('p'));
    let split = first["split"].as_str().unwrap();
    assert!(["train", "val", "holdout"].contains(&split));

    let mut blob = provenance;
    for name in ["train.jsonl", "val.jsonl", "holdout.jsonl"] {
        blob.push_str(&fs::read_to_string(output.join(name)).unwrap());
    }
    assert!(!blob.contains("alice"));
    assert!(!blob.contains("SECRET-SESSION"));

    let reloaded = EvalDataset::load(&output).unwrap();
    assert_eq!(reloaded.all_examples().len(), 20);
    for example in reloaded.all_examples() {
        assert!(example.task_input.starts_with("categorize these"));
        assert_eq!(example.expected_behavior, "do it");
        assert_eq!(example.source, "claude-code");
        assert_eq!(example.difficulty, "easy");
        assert_eq!(example.category, "c");
    }
    let golden = GoldenDatasetLoader::load(&output, None, 0, true).unwrap();
    assert_eq!(golden.all_examples().len(), 20);
}

#[test]
fn build_dataset_returns_empty_without_messages_or_relevant_examples() {
    let temporary = tempdir().unwrap();
    let history = temporary.path().join("history.jsonl");
    let importers = Importers {
        claude_code: ClaudeCodeImporter::new(&history, temporary.path().join("projects")),
        copilot: CopilotImporter::new(temporary.path().join("copilot")),
        hermes: HermesSessionImporter::new()
            .with_state_db(temporary.path().join("missing.db"))
            .with_session_dir(temporary.path().join("missing-sessions")),
    };
    let judge = StubJudge::new(|_| true);
    let sources = vec!["claude-code".to_owned(), "nonexistent-tool".to_owned()];
    let empty_output = temporary.path().join("empty-out");
    let options = BuildOptions {
        skill_name: "categorize",
        skill_text: "Sort text into topics.",
        sources: &sources,
        output_path: &empty_output,
        model: "stub",
        max_examples: 10,
        claude_projects: false,
        write_provenance: true,
        score_saved_task: false,
    };
    let dataset = build_dataset_from_external(&importers, &options, &judge).unwrap();
    assert_eq!(
        dataset.all_examples(),
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );
    assert!(!empty_output.exists());

    write_history(&history, 1);
    let reject = StubJudge::new(|_| false);
    let rejected_output = temporary.path().join("rejected-out");
    let options = BuildOptions {
        output_path: &rejected_output,
        ..options
    };
    let dataset = build_dataset_from_external(&importers, &options, &reject).unwrap();
    assert_eq!(
        dataset.all_examples(),
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );
    assert!(!rejected_output.exists());
}

#[test]
fn build_dataset_combines_multiple_sources() {
    let temporary = tempdir().unwrap();
    let history = temporary.path().join("history.jsonl");
    fs::write(
        &history,
        format!(
            "{}\n{}\n",
            json!({"display": "sort from claude code session", "sessionId": "c1"}),
            json!({"display": "sort another claude code session", "sessionId": "c2"})
        ),
    )
    .unwrap();
    let copilot_root = temporary.path().join("copilot");
    let session = copilot_root.join("copilot-session");
    fs::create_dir_all(&session).unwrap();
    fs::write(session.join("workspace.yaml"), "cwd: /test\n").unwrap();
    fs::write(
        session.join("events.jsonl"),
        format!(
            "{}\n{}\n",
            json!({"type": "user.message", "data": {"content": "sort from copilot session"}}),
            json!({"type": "assistant.message", "data": {"content": "ok"}})
        ),
    )
    .unwrap();
    let importers = Importers {
        claude_code: ClaudeCodeImporter::new(&history, temporary.path().join("projects")),
        copilot: CopilotImporter::new(&copilot_root),
        hermes: HermesSessionImporter::new()
            .with_state_db(temporary.path().join("missing.db"))
            .with_session_dir(temporary.path().join("missing-sessions")),
    };
    let judge = StubJudge::new(|_| true);
    let sources = vec!["claude-code".to_owned(), "copilot".to_owned()];
    let output = temporary.path().join("multi");
    let options = BuildOptions {
        skill_name: "sort",
        skill_text: "Sort text into topics.",
        sources: &sources,
        output_path: &output,
        model: "stub",
        max_examples: 20,
        claude_projects: false,
        write_provenance: false,
        score_saved_task: false,
    };
    let dataset = build_dataset_from_external(&importers, &options, &judge).unwrap();
    let all = dataset.all_examples();
    assert_eq!(all.len(), 3);
    let found: HashSet<&str> = all.iter().map(|example| example.source.as_str()).collect();
    assert!(found.contains("claude-code"));
    assert!(found.contains("copilot"));
    assert!(!output.join("provenance.jsonl").exists());
}

#[test]
fn source_report_reports_availability_and_counts() {
    let temporary = tempdir().unwrap();
    let projects = temporary.path().join("projects");
    let project_dir = projects.join("p");
    fs::create_dir_all(&project_dir).unwrap();
    fs::write(
        project_dir.join("S1.jsonl"),
        format!(
            "{}\n{}\n",
            json!({"type": "user", "sessionId": "S1", "message": {"role": "user", "content": "github code review please"}}),
            json!({"type": "assistant", "sessionId": "S1", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}})
        ),
    )
    .unwrap();
    let importers = Importers {
        claude_code: ClaudeCodeImporter::new(temporary.path().join("none.jsonl"), &projects),
        copilot: CopilotImporter::new(temporary.path().join("none-copilot")),
        hermes: HermesSessionImporter::new()
            .with_state_db(temporary.path().join("none.db"))
            .with_session_dir(temporary.path().join("none-sessions")),
    };
    let sources = vec![
        "claude-code".to_owned(),
        "copilot".to_owned(),
        "hermes".to_owned(),
    ];
    let off = source_report(&importers, &sources, "github-code-review", SKILL, false);
    assert_eq!(off.len(), 3);
    assert_eq!(off[0].source, "claude-code");
    assert!(!off[0].available);
    assert_eq!(off[0].messages, 0);
    assert_eq!(
        off[0].claude_projects.as_deref(),
        Some("disabled (pass --claude-projects)")
    );
    assert!(!off[1].available);
    assert!(!off[2].available);

    let on = source_report(&importers, &sources, "github-code-review", SKILL, true);
    assert!(on[0].available);
    assert_eq!(on[0].messages, 1);
    assert_eq!(on[0].paired, 1);
    assert_eq!(on[0].candidates, 1);
    assert_eq!(on[0].sessions, 1);
    assert_eq!(on[0].claude_projects.as_deref(), Some("enabled"));
    assert_eq!(on[0].to_dict()["messages"], json!(1));
}

#[test]
fn load_skill_text_loads_direct_nested_and_reports_errors() {
    let temporary = tempdir().unwrap();
    let direct_root = temporary.path().join("direct");
    let direct = direct_root.join("my-skill");
    fs::create_dir_all(&direct).unwrap();
    fs::write(
        direct.join("SKILL.md"),
        "---\nname: my-skill\n---\nDo stuff.",
    )
    .unwrap();
    let (name, text) = load_skill_text("my-skill", Some(&direct_root)).unwrap();
    assert_eq!(name, "my-skill");
    assert!(text.contains("Do stuff."));

    let nested_root = temporary.path().join("nested");
    let nested = nested_root.join("custom").join("my-skill");
    fs::create_dir_all(&nested).unwrap();
    fs::write(nested.join("SKILL.md"), "Nested skill content.").unwrap();
    let (_, nested_text) = load_skill_text("my-skill", Some(&nested_root)).unwrap();
    assert!(nested_text.contains("Nested skill content."));

    let error = load_skill_text("nonexistent-skill", Some(&direct_root)).unwrap_err();
    assert!(matches!(&error, IngestError::FileNotFound(_)));
    assert!(error.to_string().contains("not found"));

    let no_skill = temporary.path().join("no-skill");
    fs::create_dir_all(no_skill.join("my-skill")).unwrap();
    fs::write(no_skill.join("my-skill").join("README.md"), "not a skill").unwrap();
    assert!(load_skill_text("my-skill", Some(&no_skill)).is_err());

    let invalid = load_skill_text("../bad", Some(&direct_root)).unwrap_err();
    assert!(
        invalid
            .to_string()
            .contains("Expected a skill directory name")
    );
}

#[test]
fn error_paths_cover_bad_outputs_judges_and_thresholds() {
    let temporary = tempdir().unwrap();
    let history = temporary.path().join("history.jsonl");
    write_history(&history, 1);
    let importers = Importers {
        claude_code: ClaudeCodeImporter::new(&history, temporary.path().join("projects")),
        copilot: CopilotImporter::new(temporary.path().join("copilot")),
        hermes: HermesSessionImporter::new()
            .with_state_db(temporary.path().join("missing.db"))
            .with_session_dir(temporary.path().join("missing-sessions")),
    };
    let judge = StubJudge::new(|_| true);
    let sources = vec!["claude-code".to_owned()];
    let blocked_path = temporary.path().join("not-a-directory");
    fs::write(&blocked_path, "file").unwrap();
    let options = BuildOptions {
        skill_name: "categorize",
        skill_text: "Sort text into topics. Categorize content.",
        sources: &sources,
        output_path: &blocked_path,
        model: "stub",
        max_examples: 10,
        claude_projects: false,
        write_provenance: true,
        score_saved_task: false,
    };
    assert!(matches!(
        build_dataset_from_external(&importers, &options, &judge),
        Err(IngestError::Io(_))
    ));

    let zero_output = temporary.path().join("zero-out");
    let zero_options = BuildOptions {
        output_path: &zero_output,
        max_examples: 0,
        ..options
    };
    let error = build_dataset_from_external(&importers, &zero_options, &judge).unwrap_err();
    assert!(matches!(&error, IngestError::Validation(_)));
    assert!(error.to_string().contains("max_examples must be positive"));

    let missing_parent = temporary.path().join("missing-parent");
    let dataset = EvalDataset {
        train: vec![EvalExample::new("task", "b").with_group("g")],
        ..EvalDataset::default()
    };
    assert!(matches!(
        hermes_evolve_ingest::external_importers::write_provenance(&missing_parent, &dataset, None),
        Err(IngestError::Io(_))
    ));

    let fallback_dir = temporary.path().join("fallback");
    fs::create_dir_all(&fallback_dir).unwrap();
    hermes_evolve_ingest::external_importers::write_provenance(&fallback_dir, &dataset, None)
        .unwrap();
    let line = fs::read_to_string(fallback_dir.join("provenance.jsonl")).unwrap();
    assert_eq!(
        line,
        "{\"group\": \"g\", \"index\": 0, \"source\": \"synthetic\", \"split\": \"train\"}\n"
    );

    assert!(is_relevant_to_skill("anything", "anything", "anything"));
    let groups = partition_candidates(&[SessionMessage::new("hermes", "x").with_session_id("s")]);
    let total = groups.train.len() + groups.val.len() + groups.holdout.len();
    assert_eq!(total, 1);
}

// ── Hardening regressions ─────────────────────────────────────────────────

#[test]
fn case_references_handles_large_unique_id_corpus_fast() {
    let count = 2_000usize;
    let mut examples = Vec::with_capacity(count);
    for index in 0..count {
        let target = (index + 1) % count;
        let mut words: Vec<String> = (0..19).map(|w| format!("word{w}")).collect();
        words.insert(0, format!("C{target:07}"));
        examples
            .push(EvalExample::new(words.join(" "), "rubric").with_case_id(format!("C{index:07}")));
    }
    let started = std::time::Instant::now();
    let references = case_references(&examples).unwrap();
    let elapsed = started.elapsed();
    assert_eq!(references.len(), count);
    for (index, &(owner, source)) in references.iter().enumerate() {
        assert_eq!(source, index);
        assert_eq!(owner, (index + 1) % count);
    }
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "case_references took {elapsed:?}"
    );

    assert_case_id_longest_match_tie_breaking();
}

fn assert_case_id_longest_match_tie_breaking() {
    let word_ties = vec![
        EvalExample::new("plain rule body", "r").with_case_id("case-abc"),
        EvalExample::new("another rule body", "r").with_case_id("case-abc-extra"),
        EvalExample::new("review case-abc-extra now", "r").with_case_id("ref-0001"),
        EvalExample::new("review case-abc now", "r").with_case_id("ref-0002"),
    ];
    assert_eq!(case_references(&word_ties).unwrap(), vec![(1, 2), (0, 3)]);

    let special_ties = vec![
        EvalExample::new("plain", "r").with_case_id("case"),
        EvalExample::new("plain two", "r").with_case_id("case 123"),
        EvalExample::new("plain three", "r").with_case_id("case 123 extra"),
        EvalExample::new("review case 123 extra now", "r").with_case_id("ref-0003"),
        EvalExample::new("review case 123 now", "r").with_case_id("ref-0004"),
        EvalExample::new("plain five", "r").with_case_id("R-0007"),
        EvalExample::new("plain six", "r").with_case_id("R-0007/A"),
        EvalExample::new("check R-0007/A now", "r").with_case_id("ref-0007"),
    ];
    assert_eq!(
        case_references(&special_ties).unwrap(),
        vec![(2, 3), (1, 4), (6, 7)]
    );
}

#[test]
fn symbol_only_task_inputs_do_not_collapse_in_dedupe_or_token_set() {
    assert_eq!(normalize_text("=>"), "=>");
    assert_eq!(normalize_text("[]"), "[]");
    assert_eq!(normalize_text("   "), "");
    assert_eq!(normalize_text("Hello, world!"), "hello world");
    assert_eq!(token_set("=>"), BTreeSet::from(["=>".to_owned()]));
    assert_eq!(token_set("[]"), BTreeSet::from(["[]".to_owned()]));
    assert!(token_set("   ").is_empty());
    assert_eq!(jaccard(&token_set("=>"), &token_set("[]")), 0.0);
    let rows = vec![
        EvalExample::new("=>", "arrow"),
        EvalExample::new("[]", "brackets"),
    ];
    let deduped = dedupe_near_duplicates(&rows, NEAR_DUPLICATE).unwrap();
    assert_eq!(deduped.len(), 2);
    assert_eq!(deduped, rows);
}

#[test]
fn audit_leakage_reports_val_holdout_leak_when_also_in_train() {
    let dataset = EvalDataset {
        train: vec![general_example("shared prompt", "golden")],
        val: vec![general_example("shared prompt", "golden")],
        holdout: vec![general_example("shared prompt", "golden")],
    };
    let findings = audit_leakage(&dataset, None::<f64>).unwrap();
    assert_eq!(findings.len(), 3);
    assert!(
        findings
            .iter()
            .all(|finding| finding.kind == "duplicate_input")
    );
    assert_eq!(
        findings
            .iter()
            .map(|finding| finding.key.as_str())
            .collect::<Vec<_>>(),
        vec![
            "train:1 / val:1",
            "train:1 / holdout:1",
            "val:1 / holdout:1"
        ]
    );
    let pairs: Vec<Vec<&str>> = findings
        .iter()
        .map(|finding| finding.splits.iter().map(String::as_str).collect())
        .collect();
    assert_eq!(
        pairs,
        vec![
            vec!["train", "val"],
            vec!["holdout", "train"],
            vec!["holdout", "val"]
        ]
    );
}

#[test]
fn eval_dataset_save_refuses_symlink_and_load_rejects_oversized_int() {
    let temporary = tempdir().unwrap();

    #[cfg(unix)]
    {
        let target_dir = temporary.path().join("symlink-dataset");
        fs::create_dir_all(&target_dir).unwrap();
        let link_target = temporary.path().join("destination.txt");
        fs::write(&link_target, "unchanged").unwrap();
        std::os::unix::fs::symlink(&link_target, target_dir.join("train.jsonl")).unwrap();
        let dataset = EvalDataset {
            train: vec![EvalExample::new("task", "rubric")],
            ..EvalDataset::default()
        };
        let error = dataset.save(&target_dir).unwrap_err();
        assert!(matches!(error, IngestError::Validation(_)));
        assert!(error.to_string().contains("refusing symlink"), "{error}");
        assert_eq!(fs::read_to_string(&link_target).unwrap(), "unchanged");
    }

    let invalid_dir = temporary.path().join("oversized");
    fs::create_dir_all(&invalid_dir).unwrap();
    fs::write(
        invalid_dir.join("train.jsonl"),
        "{\"task_input\": \"x\", \"expected_behavior\": \"y\", \"extra\": 18446744073709551616}\n",
    )
    .unwrap();
    let error = EvalDataset::load(&invalid_dir).unwrap_err();
    assert!(matches!(error, IngestError::GoldenCase(_)), "{error:?}");
    assert!(error.to_string().contains("64-bit"), "{error}");
}

#[cfg(unix)]
#[test]
fn eval_dataset_load_refuses_symlinked_split_and_ancestor_dir() {
    use std::os::unix::fs::symlink;

    let temporary = tempdir().unwrap();
    let valid_line = "{\"task_input\": \"x\", \"expected_behavior\": \"y\"}\n";

    let split_dir = temporary.path().join("symlinked-split");
    fs::create_dir_all(&split_dir).unwrap();
    let real_split = temporary.path().join("real-train.jsonl");
    fs::write(&real_split, valid_line).unwrap();
    symlink(&real_split, split_dir.join("train.jsonl")).unwrap();
    let error = EvalDataset::load(&split_dir).unwrap_err();
    assert!(
        matches!(
            &error,
            IngestError::Io(io_error) if io_error.kind() == std::io::ErrorKind::InvalidInput
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("refusing symlink"), "{error}");

    let real_parent = temporary.path().join("real-parent");
    let real_dataset = real_parent.join("dataset");
    fs::create_dir_all(&real_dataset).unwrap();
    fs::write(real_dataset.join("train.jsonl"), valid_line).unwrap();
    let linked_parent = temporary.path().join("linked-parent");
    symlink(&real_parent, &linked_parent).unwrap();
    let error = EvalDataset::load(&linked_parent.join("dataset")).unwrap_err();
    assert!(
        matches!(
            &error,
            IngestError::Io(io_error) if io_error.kind() == std::io::ErrorKind::InvalidInput
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("refusing symlink"), "{error}");

    let loaded = EvalDataset::load(&real_dataset).unwrap();
    assert_eq!(loaded.train.len(), 1);
    assert_eq!(loaded.train[0].task_input, "x");
}

#[test]
fn select_diverse_considers_the_whole_pool() {
    let mut pool: Vec<EvalExample> = (0..MAX_DIVERSITY_ITEMS)
        .map(|index| general_example(&format!("alpha{index}"), "golden").with_category("a"))
        .collect();
    pool.push(general_example("omega only", "golden").with_category("b"));
    let selected = select_diverse(&pool, 2, 5);
    let categories: BTreeSet<&str> = selected
        .iter()
        .map(|example| example.category.as_str())
        .collect();
    assert_eq!(
        categories,
        BTreeSet::from(["a", "b"]),
        "selection must not silently drop entries past the diversity reporting cap"
    );
}

#[test]
fn synthetic_parse_redacts_pii_and_drops_secret_cases() {
    let email = ["alice", "example.org"].join("@");
    let second_email = ["bob", "example.net"].join("@");
    let secret = concat!("sk-", "ant-api03-abcdefghijklmnopqrstuvwxyz");
    let home_path = ["", "home", "alice", "project"].join("/");
    let payload = json!([
        {
            "task_input": format!("Review {home_path} and mail {email}"),
            "expected_behavior": format!("Reply to {second_email}\u{0007}"),
            "difficulty": "easy",
            "category": "review",
        },
        {
            "task_input": format!("Use {secret} please"),
            "expected_behavior": "never persisted",
        }
    ])
    .to_string();
    let examples = parse_synthetic_examples(&payload).unwrap();
    assert_eq!(examples.len(), 1);
    assert!(!examples[0].task_input.contains("alice"));
    assert!(!examples[0].expected_behavior.contains("bob"));
    assert!(examples[0].task_input.contains("<email>"));
    assert!(examples[0].expected_behavior.contains("<email>"));
    assert!(!examples[0].expected_behavior.contains('\u{0007}'));
}

#[cfg(unix)]
#[test]
fn provenance_write_refuses_symlink_targets() {
    use std::os::unix::fs::symlink;

    let temporary = tempdir().unwrap();
    let output = temporary.path().join("output");
    fs::create_dir_all(&output).unwrap();
    let outside = temporary.path().join("outside.jsonl");
    fs::write(&outside, "unchanged\n").unwrap();
    symlink(&outside, output.join("provenance.jsonl")).unwrap();
    let dataset = EvalDataset {
        train: vec![EvalExample::new("task", "b").with_group("g")],
        ..EvalDataset::default()
    };
    let error = hermes_evolve_ingest::external_importers::write_provenance(&output, &dataset, None)
        .unwrap_err();
    assert!(error.to_string().contains("symlink"), "{error}");
    assert_eq!(fs::read_to_string(&outside).unwrap(), "unchanged\n");
}

#[cfg(unix)]
#[test]
fn dataset_load_refuses_a_fifo_split_without_blocking() {
    use std::process::Command;

    let temporary = tempdir().unwrap();
    let dataset_dir = temporary.path().join("dataset");
    fs::create_dir_all(&dataset_dir).unwrap();
    match Command::new("mkfifo")
        .arg(dataset_dir.join("train.jsonl"))
        .status()
    {
        Ok(status) if status.success() => {}
        _ => return,
    }
    let error = EvalDataset::load(&dataset_dir).unwrap_err();
    assert!(
        matches!(
            &error,
            IngestError::Io(io_error) if io_error.kind() == std::io::ErrorKind::InvalidInput
        ),
        "{error:?}"
    );
}
