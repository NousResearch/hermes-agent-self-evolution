//! Integration tests for dataset loading, splitting, and auditing contracts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::assigning_clones,
    clippy::type_complexity
)]

use std::fs;

use serde_json::{Value, json};
use tempfile::tempdir;

use hermes_evolve_dataset::audit::{
    MAX_NEAR_COMPARISONS, MAX_NEAR_PAIRS, NEAR_DUPLICATE_THRESHOLD, audit_dataset, audit_leakage,
    audit_leakage_default, audit_leakage_default_checked, balance_summary, compare_sampling,
    dedupe_near_duplicates_default, diversity_report, label_coverage, leakage_errors,
    normalized_input, repeated_tasks, select_diverse, straddling_groups, task_vote_key,
    validate_dataset, validate_exact_labels, validate_no_straddling_groups,
};
use hermes_evolve_dataset::error::DatasetError;
use hermes_evolve_dataset::io::{
    JsonlLoadOptions, JsonlWriteOptions, MAX_BLANK_LINES, MAX_LINE_BYTES, load_dataset_dir,
    load_golden_dataset_with_history, load_jsonl, load_jsonl_with_options, load_split,
    load_split_named, require_complete_splits, save_dataset, write_jsonl, write_jsonl_with_options,
};
use hermes_evolve_dataset::split::{
    link_related_default, link_related_default_checked, split_examples, split_examples_checked,
};
use hermes_evolve_dataset::types::{
    DatasetSplit, EvalExample, KIND_AUDIT_ERROR, Split, SplitCounts, exact_target, normalize_case,
};

fn sample(task: &str) -> EvalExample {
    EvalExample::new(task, "expected behavior")
}

fn grouped_example(task: &str, group: &str) -> EvalExample {
    let mut example = sample(task);
    example.group = group.to_owned();
    example
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| String::from(*value)).collect()
}

fn assert_split(dataset: &DatasetSplit, train: &[&str], val: &[&str], holdout: &[&str]) {
    let names = |examples: &[EvalExample]| {
        examples
            .iter()
            .map(|example| example.task_input.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&dataset.train), strings(train));
    assert_eq!(names(&dataset.val), strings(val));
    assert_eq!(names(&dataset.holdout), strings(holdout));
}

#[test]
fn jsonl_round_trip_preserves_fields() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("golden.jsonl");
    let examples = vec![
        EvalExample {
            task_input: "Explain disk usage".to_owned(),
            expected_behavior: "Mentions df -h".to_owned(),
            difficulty: "easy".to_owned(),
            category: "ops".to_owned(),
            source: "golden".to_owned(),
            group: "g1".to_owned(),
            case_id: "case-1".to_owned(),
            skill: "demo".to_owned(),
        },
        EvalExample::new("Summarize the log", "Names the failing service"),
    ];
    write_jsonl(&path, &examples).unwrap();
    assert_eq!(load_jsonl(&path).unwrap(), examples);

    let text = fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    let first: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(first["task_input"], "Explain disk usage");
    assert_eq!(first["expected_behavior"], "Mentions df -h");
    assert_eq!(first["difficulty"], "easy");
    assert_eq!(first["category"], "ops");
    assert_eq!(first["source"], "golden");
    assert_eq!(first["group"], "g1");
    assert_eq!(first["case_id"], "case-1");
    assert_eq!(first["skill"], "demo");
    let second: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(second["difficulty"], "medium");
    assert_eq!(second["category"], "general");
    assert_eq!(second["source"], "synthetic");
    assert!(second.get("group").is_none());
    assert!(second.get("case_id").is_none());
    assert!(second.get("skill").is_none());
}

#[test]
fn malformed_lines_report_their_location() {
    let dir = tempdir().unwrap();
    let invalid = dir.path().join("invalid.jsonl");
    fs::write(&invalid, "{not json\n").unwrap();
    let error = load_jsonl(&invalid).unwrap_err();
    assert!(matches!(&error, DatasetError::MalformedLine(_)));
    assert!(error.to_string().contains(":1:"));
    assert!(error.to_string().contains("invalid JSON"));

    let missing = dir.path().join("missing.jsonl");
    fs::write(
        &missing,
        "{\"task_input\":\"ok\",\"expected_behavior\":\"fine\"}\n\n{\"id\":\"x\",\"input\":\"a\"}\n",
    )
    .unwrap();
    let error = load_jsonl(&missing).unwrap_err();
    assert!(matches!(&error, DatasetError::Validation(_)));
    assert!(error.to_string().contains(":3:"));
    assert!(error.to_string().contains("missing expected"));

    let wrong_type = dir.path().join("array.jsonl");
    fs::write(&wrong_type, "[1,2]\n").unwrap();
    let error = load_jsonl(&wrong_type).unwrap_err();
    assert!(error.to_string().contains("JSON object"));
}

#[test]
fn oversized_lines_are_rejected() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("oversized.jsonl");
    let padding = "a".repeat(MAX_LINE_BYTES);
    fs::write(
        &path,
        format!("{{\"task_input\":\"{padding}\",\"expected_behavior\":\"b\"}}\n"),
    )
    .unwrap();
    let error = load_jsonl(&path).unwrap_err();
    assert!(matches!(&error, DatasetError::OversizedLine(_)));
    assert!(error.to_string().contains("exceeds"));

    let example = sample("task");
    let options = JsonlWriteOptions {
        allow_empty: false,
        max_line_bytes: 32,
    };
    let error = write_jsonl_with_options(&path, &[example], &options).unwrap_err();
    assert!(matches!(&error, DatasetError::OversizedLine(_)));
}

#[test]
fn duplicate_ids_are_rejected() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("dupes.jsonl");
    fs::write(
        &path,
        "{\"id\":\"a1\",\"input\":\"x\",\"expected\":\"y\"}\n\n{\"id\":\"a1\",\"input\":\"z\",\"expected\":\"y\"}\n",
    )
    .unwrap();
    let error = load_jsonl(&path).unwrap_err();
    assert!(matches!(&error, DatasetError::DuplicateId(_)));
    assert!(
        error
            .to_string()
            .contains(":3: duplicate id 'a1' (first on line 1)")
    );

    let mut first = sample("one");
    first.case_id = "dup".to_owned();
    let mut second = sample("two");
    second.case_id = "dup".to_owned();
    let out = dir.path().join("out.jsonl");
    let error = write_jsonl(&out, &[first, second]).unwrap_err();
    assert!(matches!(&error, DatasetError::DuplicateId(_)));
}

#[test]
fn empty_inputs_are_rejected_unless_allowed() {
    let dir = tempdir().unwrap();
    let empty = dir.path().join("empty.jsonl");
    fs::write(&empty, "\n  \n").unwrap();
    let error = load_jsonl(&empty).unwrap_err();
    assert!(matches!(&error, DatasetError::EmptyInput(_)));
    let options = JsonlLoadOptions {
        allow_empty: true,
        ..JsonlLoadOptions::default()
    };
    assert!(
        load_jsonl_with_options(&empty, &options)
            .unwrap()
            .is_empty()
    );

    let out = dir.path().join("out.jsonl");
    let error = write_jsonl(&out, &[]).unwrap_err();
    assert!(matches!(&error, DatasetError::EmptyInput(_)));
}

#[test]
fn split_matches_reference_seeded_order() {
    let ungrouped: Vec<EvalExample> = (0..20).map(|i| sample(&format!("task {i}"))).collect();
    let split = split_examples(&ungrouped, 0.5, 0.25, 0);
    assert_split(
        &split,
        &[
            "task 18", "task 4", "task 0", "task 7", "task 19", "task 10", "task 11", "task 15",
            "task 14", "task 1",
        ],
        &["task 8", "task 17", "task 12", "task 5", "task 3"],
        &["task 6", "task 13", "task 9", "task 16", "task 2"],
    );

    let seven: Vec<EvalExample> = (0..7).map(|i| sample(&format!("task {i}"))).collect();
    let cases: [(i64, [&str; 3], [&str; 2], [&str; 2]); 4] = [
        (
            0,
            ["task 4", "task 0", "task 5"],
            ["task 2", "task 3"],
            ["task 1", "task 6"],
        ),
        (
            1,
            ["task 3", "task 2", "task 0"],
            ["task 6", "task 4"],
            ["task 5", "task 1"],
        ),
        (
            2,
            ["task 2", "task 4", "task 5"],
            ["task 3", "task 0"],
            ["task 1", "task 6"],
        ),
        (
            42,
            ["task 1", "task 2", "task 6"],
            ["task 3", "task 0"],
            ["task 4", "task 5"],
        ),
    ];
    for (seed, train, val, holdout) in cases {
        let dataset = split_examples(&seven, 0.5, 0.25, seed);
        assert_split(&dataset, &train, &val, &holdout);
        assert_eq!(dataset, split_examples(&seven, 0.5, 0.25, seed));
    }
}

#[test]
fn split_keeps_groups_together_and_breaks_ties_in_order() {
    let grouped: Vec<EvalExample> = (0..12)
        .map(|i| grouped_example(&format!("task {i}"), &format!("s{}", i % 4)))
        .collect();
    let split = split_examples(&grouped, 0.5, 0.25, 0);
    assert_split(
        &split,
        &["task 2", "task 6", "task 10", "task 3", "task 7", "task 11"],
        &["task 0", "task 4", "task 8"],
        &["task 1", "task 5", "task 9"],
    );
    assert_eq!(split, split_examples(&grouped, 0.5, 0.25, 0));
    assert!(straddling_groups(&split).is_empty());

    let mut mixed = Vec::new();
    for i in 0..6 {
        let group = format!("g{i}");
        mixed.push(grouped_example(&format!("g{i}-0"), &group));
        if i % 2 == 0 {
            mixed.push(grouped_example(&format!("g{i}-1"), &group));
        }
        if i == 0 || i == 3 {
            mixed.push(grouped_example(&format!("g{i}-2"), &group));
        }
    }
    mixed.extend((0..5).map(|i| sample(&format!("u{i}"))));
    let split = split_examples(&mixed, 0.5, 0.25, 0);
    assert_split(
        &split,
        &["g0-0", "g0-1", "g0-2", "g2-0", "g2-1", "u1", "u2", "u0"],
        &["g3-0", "g3-2", "u3", "g5-0"],
        &["g4-0", "g4-1", "u4", "g1-0"],
    );
    assert!(straddling_groups(&split).is_empty());
}

#[test]
fn straddling_groups_are_detected() {
    let dataset = DatasetSplit {
        train: vec![grouped_example("alpha one", "shared")],
        val: vec![grouped_example("beta two", "other")],
        holdout: vec![grouped_example("gamma three", "shared")],
    };
    assert_eq!(straddling_groups(&dataset), vec!["shared".to_owned()]);
    let report = audit_dataset(&dataset);
    assert!(!report.ok);
    let finding = report
        .leakage
        .iter()
        .find(|finding| finding.kind == "shared_group")
        .unwrap();
    assert_eq!(finding.key, "train:1 / holdout:1");
    assert_eq!(
        finding.splits,
        vec!["holdout".to_owned(), "train".to_owned()]
    );
    assert!(matches!(
        validate_no_straddling_groups(&dataset),
        Err(DatasetError::StraddlingGroup(_))
    ));
    assert!(validate_dataset(&dataset).is_err());

    let clean = DatasetSplit {
        train: vec![grouped_example("alpha one", "g1")],
        val: vec![grouped_example("beta two", "g2")],
        holdout: vec![grouped_example("gamma three", "g3")],
    };
    assert!(straddling_groups(&clean).is_empty());
    assert!(validate_dataset(&clean).is_ok());
}

#[test]
fn audit_reports_summary_counts_and_label_coverage() {
    let mut first = EvalExample::new("alpha one", "exact:17");
    first.difficulty = "easy".to_owned();
    first.category = "math".to_owned();
    first.source = "golden".to_owned();
    first.group = "g1".to_owned();
    first.case_id = "c1".to_owned();
    let mut second = EvalExample::new("beta two", "json:{\"limit\":17}");
    second.difficulty = "hard".to_owned();
    second.category = "ops".to_owned();
    second.source = "golden".to_owned();
    second.group = "g2".to_owned();
    second.case_id = "c2".to_owned();
    let mut third = EvalExample::new("gamma three", "prose rubric");
    third.category = "math".to_owned();
    third.group = "g3".to_owned();
    let mut fourth = EvalExample::new("delta four", "another rubric");
    fourth.category = "ops".to_owned();
    fourth.group = "g4".to_owned();
    let dataset = DatasetSplit {
        train: vec![first, second],
        val: vec![third],
        holdout: vec![fourth],
    };

    let report = audit_dataset(&dataset);
    assert!(report.ok);
    assert_eq!(
        report.splits,
        SplitCounts {
            train: 2,
            val: 1,
            holdout: 1,
        }
    );
    assert_eq!(report.linked_groups, 4);
    assert!(report.repeated_tasks.is_empty());
    assert!(report.leakage.is_empty());
    assert_eq!(report.diversity.n, 4);
    assert_eq!(report.diversity.categories, 2);
    assert_eq!(
        report.diversity.difficulties,
        vec!["easy".to_owned(), "hard".to_owned(), "medium".to_owned()]
    );

    let coverage = label_coverage(&dataset);
    assert_eq!(coverage.total, 4);
    assert_eq!(coverage.exact_labels, 1);
    assert_eq!(coverage.json_labels, 1);
    assert_eq!(coverage.difficulties.get("easy"), Some(&1));
    assert_eq!(coverage.difficulties.get("hard"), Some(&1));
    assert_eq!(coverage.difficulties.get("medium"), Some(&2));
    assert_eq!(coverage.categories.get("math"), Some(&2));
    assert_eq!(coverage.categories.get("ops"), Some(&2));
    assert_eq!(coverage.sources.get("golden"), Some(&2));
    assert_eq!(coverage.sources.get("synthetic"), Some(&2));

    let balance = balance_summary(&dataset);
    assert_eq!(balance.train, 2);
    assert_eq!(balance.val, 1);
    assert_eq!(balance.holdout, 1);
    assert_eq!(balance.total, 4);
    assert!((balance.train_ratio - 0.5).abs() < 1e-12);
    assert!((balance.val_ratio - 0.25).abs() < 1e-12);
    assert!((balance.holdout_ratio - 0.25).abs() < 1e-12);
    assert!(validate_exact_labels(&dataset).is_ok());
}

#[test]
fn duplicate_inputs_and_near_duplicates_are_audited() {
    let duplicate = DatasetSplit {
        train: vec![grouped_example("Distinct topic number three", "g1")],
        holdout: vec![grouped_example("distinct   TOPIC number three!", "g2")],
        ..DatasetSplit::default()
    };
    let findings = audit_leakage_default(&duplicate);
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].kind, "duplicate_input");
    assert_eq!(findings[0].key, "train:1 / holdout:1");
    assert_eq!(
        findings[0].splits,
        vec!["holdout".to_owned(), "train".to_owned()]
    );
    assert_eq!(leakage_errors(&findings).len(), 1);
    assert!(!audit_dataset(&duplicate).ok);

    let base = (0..20)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let near = DatasetSplit {
        train: vec![sample(&base)],
        holdout: vec![sample(&format!("{base} extra"))],
        ..DatasetSplit::default()
    };
    let findings = audit_leakage_default(&near);
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].kind, "near_duplicate");
    assert_eq!(findings[0].key, "train:1 / holdout:1");
    assert_eq!(
        findings[0].splits,
        vec!["holdout".to_owned(), "train".to_owned()]
    );
    assert!(findings[0].similarity.is_some());
    assert!(leakage_errors(&findings).is_empty());
    assert!(audit_dataset(&near).ok);
}

#[test]
fn repeated_tasks_use_case_folded_identity() {
    let dataset = DatasetSplit {
        val: vec![
            EvalExample::new("Private result from Straße!", "exact:7"),
            EvalExample::new("PRIVATE result from STRASSE", "exact:0"),
        ],
        ..DatasetSplit::default()
    };
    let repeats = repeated_tasks(&dataset);
    assert_eq!(repeats.len(), 1);
    assert_eq!(repeats[0].first_split, "val");
    assert_eq!(repeats[0].first, 1);
    assert_eq!(repeats[0].split, "val");
    assert_eq!(repeats[0].repeat, 2);
    assert!(!audit_dataset(&dataset).ok);
    assert_eq!(task_vote_key("!"), "!");
    assert_eq!(task_vote_key("?"), "?");
}

#[test]
fn structured_rows_and_exact_labels_validate() {
    let row = json!({
        "id": "c1",
        "skill": "s",
        "input": {"scenario": "disk full", "question": "severity?"},
        "expected": {
            "severity": "high",
            "must_include": ["free space"],
            "must_avoid": ["rm -rf /"]
        },
        "judge": {"criteria": ["names severity"]}
    });
    let example = normalize_case(&row, "golden.jsonl:1").unwrap();
    assert_eq!(example.case_id, "c1");
    assert_eq!(example.skill, "s");
    assert_eq!(example.source, "golden");
    let parsed: Value = serde_json::from_str(&example.task_input).unwrap();
    assert_eq!(parsed["scenario"], "disk full");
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
            "missing {needle}"
        );
    }
    let fallback = normalize_case(
        &json!({"id": "i", "input": "x", "expected": {"category": "edge"}, "judge": "ok"}),
        "row",
    )
    .unwrap();
    assert_eq!(fallback.category, "edge");

    let contradiction = normalize_case(
        &json!({"input": "x", "expected": {"must_include": ["A"], "must_avoid": ["a"]}}),
        "row",
    );
    assert!(
        contradiction
            .unwrap_err()
            .to_string()
            .contains("contradict")
    );
    let mixed = normalize_case(
        &json!({"input": "x", "expected": "exact:17", "judge": "use prose"}),
        "cases:7",
    );
    assert!(mixed.unwrap_err().to_string().contains("separate exact:"));
    let exact = normalize_case(
        &json!({"input": "x", "expected": " exact:17 ", "judge": ""}),
        "row",
    )
    .unwrap();
    assert_eq!(exact.expected_behavior, "exact:17");

    assert_eq!(exact_target("exact: 17 ").unwrap(), "17");
    assert_eq!(
        exact_target("json: {\"b\": 2, \"a\": 1}").unwrap(),
        "{\"a\":1,\"b\":2}"
    );
    assert!(exact_target("exact:   ").is_err());
    assert!(exact_target("json: {\"a\": 1.5}").is_err());
    let valid = DatasetSplit {
        train: vec![EvalExample::new("q", "exact:7")],
        ..DatasetSplit::default()
    };
    assert!(validate_exact_labels(&valid).is_ok());
    let invalid = DatasetSplit {
        holdout: vec![EvalExample::new("q", "json: not-json")],
        ..DatasetSplit::default()
    };
    assert!(validate_exact_labels(&invalid).is_err());
}

#[test]
fn linking_dedupe_and_diverse_selection_are_deterministic() {
    let base = (0..20)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let rows = vec![
        EvalExample::new(base.clone(), "b"),
        EvalExample::new(format!("{base} w0"), "b"),
        EvalExample::new("something else entirely", "b"),
    ];
    let deduped = dedupe_near_duplicates_default(&rows);
    assert_eq!(deduped.len(), 2);
    assert_eq!(deduped[0].task_input, base);
    assert_eq!(deduped[1].task_input, "something else entirely");
    assert_eq!(diversity_report(&rows).near_duplicate_pairs, 1);

    let linked = link_related_default(&rows);
    assert!(!linked[0].group.is_empty());
    assert_eq!(linked[0].group, linked[1].group);

    let pool: Vec<EvalExample> = (0..12)
        .map(|i| {
            let mut example = EvalExample::new(format!("unique task {i} alpha{i}"), "b");
            example.category = if i % 2 == 0 {
                "even".to_owned()
            } else {
                "odd".to_owned()
            };
            example
        })
        .collect();
    let first = select_diverse(&pool, 5, 3);
    let second = select_diverse(&pool, 5, 3);
    assert_eq!(first, second);
    assert_eq!(first.len(), 5);
    let comparison = compare_sampling(&pool, 5, 4);
    assert_eq!(comparison.k, 5);
    assert_eq!(comparison.trials, 4);
    assert_eq!(comparison.pool, 12);
}

#[test]
fn split_names_and_dataset_directory_round_trip() {
    assert_eq!(Split::parse("train").unwrap(), Split::Train);
    assert!(matches!(
        Split::parse("test"),
        Err(DatasetError::InvalidSplit(_))
    ));
    assert_eq!("holdout".parse::<Split>().unwrap(), Split::Holdout);

    let dir = tempdir().unwrap();
    let dataset = DatasetSplit {
        train: vec![sample("one")],
        val: vec![sample("two")],
        holdout: vec![sample("three")],
    };
    save_dataset(dir.path(), &dataset).unwrap();
    assert_eq!(load_dataset_dir(dir.path()).unwrap(), dataset);
    assert_eq!(load_split(dir.path(), Split::Val).unwrap().len(), 1);
    assert!(load_split_named(dir.path(), "bogus").is_err());
}

#[test]
fn history_mode_requires_complete_current_splits() {
    let dir = tempdir().unwrap();
    let saved = DatasetSplit {
        holdout: vec![sample("prior")],
        ..DatasetSplit::default()
    };

    let complete = dir.path().join("complete");
    save_dataset(&complete, &saved).unwrap();
    assert!(require_complete_splits(&complete).unwrap());

    for missing in ["train", "val", "holdout"] {
        let partial = dir.path().join(format!("partial-{missing}"));
        save_dataset(&partial, &saved).unwrap();
        fs::remove_file(partial.join(format!("{missing}.jsonl"))).unwrap();
        let error = require_complete_splits(&partial).unwrap_err().to_string();
        assert!(error.contains(&format!("{missing}.jsonl")), "{error}");
    }

    let only_holdout = dir.path().join("only-holdout");
    save_dataset(&only_holdout, &saved).unwrap();
    fs::remove_file(only_holdout.join("train.jsonl")).unwrap();
    fs::remove_file(only_holdout.join("val.jsonl")).unwrap();
    assert_eq!(
        require_complete_splits(&only_holdout)
            .unwrap_err()
            .to_string(),
        "Incomplete current split directory: missing train.jsonl, val.jsonl"
    );

    let empty = dir.path().join("empty");
    fs::create_dir(&empty).unwrap();
    assert!(!require_complete_splits(&empty).unwrap());

    let golden_only = dir.path().join("golden-only");
    fs::create_dir(&golden_only).unwrap();
    write_jsonl(&golden_only.join("golden.jsonl"), &[sample("fresh")]).unwrap();
    assert!(!require_complete_splits(&golden_only).unwrap());
}

#[test]
fn history_loader_refuses_partial_splits_and_accepts_golden_sources() {
    let dir = tempdir().unwrap();
    let current = dir.path().join("current");
    let saved = DatasetSplit {
        holdout: vec![sample("prior")],
        ..DatasetSplit::default()
    };
    save_dataset(&current, &saved).unwrap();
    fs::remove_file(current.join("holdout.jsonl")).unwrap();
    let error = load_golden_dataset_with_history(&current, None, 0, true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("holdout.jsonl"), "{error}");

    let rows: Vec<EvalExample> = (0..12)
        .map(|index| sample(&format!("fresh topic {index}")))
        .collect();
    let golden = current.join("golden.jsonl");
    write_jsonl(&golden, &rows).unwrap();
    let loaded = load_golden_dataset_with_history(&golden, None, 0, true).unwrap();
    assert_eq!(loaded.all_examples().len(), 12);

    let golden_only = dir.path().join("golden-only");
    fs::create_dir(&golden_only).unwrap();
    write_jsonl(&golden_only.join("golden.jsonl"), &rows).unwrap();
    let loaded = load_golden_dataset_with_history(&golden_only, None, 0, true).unwrap();
    assert_eq!(loaded.all_examples().len(), 12);
}

#[cfg(unix)]
#[test]
fn dangling_split_symlink_still_counts_as_a_saved_assignment() {
    let dir = tempdir().unwrap();
    let current = dir.path().join("current");
    fs::create_dir(&current).unwrap();
    std::os::unix::fs::symlink("missing-target", current.join("holdout.jsonl")).unwrap();
    let error = require_complete_splits(&current).unwrap_err().to_string();
    assert_eq!(
        error,
        "Incomplete current split directory: missing train.jsonl, val.jsonl"
    );
}

#[test]
fn previous_exposure_is_directional_and_private() {
    let dir = tempdir().unwrap();
    let old = dir.path().join("old");
    let new = dir.path().join("new");
    let mut private = grouped_example("private text", "secret-family");
    private.case_id = "old-case".to_owned();
    let mut development = sample("development");
    development.case_id = "private-id".to_owned();
    let previous = DatasetSplit {
        train: vec![private],
        val: vec![development],
        holdout: vec![sample("retained")],
    };
    save_dataset(&old, &previous).unwrap();
    let mut current = DatasetSplit {
        train: vec![sample("other")],
        val: vec![sample("check")],
        holdout: vec![sample("retained")],
    };
    save_dataset(&new, &current).unwrap();

    let development = hermes_evolve_dataset::io::load_previous_development(&old, None).unwrap();
    let clean = hermes_evolve_dataset::audit::previous_exposure(&current, &development).unwrap();
    assert!(clean.is_empty());

    current.holdout.extend([
        sample("PRIVATE text!"),
        grouped_example("variant", "secret-family"),
        {
            let mut example = sample("reworded");
            example.case_id = "private-id".to_owned();
            example
        },
    ]);
    save_dataset(&new, &current).unwrap();
    let current = load_dataset_dir(&new).unwrap();
    let ordinary = audit_dataset(&current);
    assert!(ordinary.ok);
    let exposure = hermes_evolve_dataset::audit::previous_exposure(&current, &development).unwrap();
    assert_eq!(
        serde_json::to_value(&exposure).unwrap(),
        json!([
            {"holdout": 2, "previous": "train:1", "kind": "task"},
            {"holdout": 3, "previous": "train:1", "kind": "group"},
            {"holdout": 4, "previous": "val:1", "kind": "id"},
        ])
    );
    let mut report = ordinary;
    report.ok &= exposure.is_empty();
    report.previous_exposure = Some(exposure);
    let rendered = serde_json::to_string(&report).unwrap();
    assert!(!report.ok);
    assert!(!rendered.to_lowercase().contains("private"));
    assert!(!rendered.contains("secret-family"));
}

#[test]
fn previous_exposure_requires_evidence_not_row_positions() {
    let dir = tempdir().unwrap();
    let old = dir.path().join("old");
    let new = dir.path().join("new");
    let previous = DatasetSplit {
        train: vec![grouped_example("past", "linked:0:")],
        ..DatasetSplit::default()
    };
    save_dataset(&old, &previous).unwrap();
    let current = DatasetSplit {
        train: vec![sample("fresh")],
        holdout: vec![grouped_example("independent", "linked:0:")],
        ..DatasetSplit::default()
    };
    save_dataset(&new, &current).unwrap();
    let development = hermes_evolve_dataset::io::load_previous_development(&old, None).unwrap();
    assert!(
        hermes_evolve_dataset::audit::previous_exposure(&current, &development)
            .unwrap()
            .is_empty()
    );

    fs::remove_file(old.join("val.jsonl")).unwrap();
    for invalid in [&old, &old.join("train.jsonl")] {
        assert!(hermes_evolve_dataset::io::load_previous_development(invalid, None).is_err());
    }
    save_dataset(&old, &DatasetSplit::default()).unwrap();
    let empty = hermes_evolve_dataset::io::load_previous_development(&old, None).unwrap();
    assert!(hermes_evolve_dataset::audit::previous_exposure(&current, &empty).is_err());

    let previous = DatasetSplit {
        train: vec![sample("past")],
        ..DatasetSplit::default()
    };
    save_dataset(&old, &previous).unwrap();
    let current = DatasetSplit {
        train: vec![sample("fresh")],
        ..DatasetSplit::default()
    };
    save_dataset(&new, &current).unwrap();
    let development = hermes_evolve_dataset::io::load_previous_development(&old, None).unwrap();
    assert!(hermes_evolve_dataset::audit::previous_exposure(&current, &development).is_err());
}

#[test]
fn synthetic_groups_survive_deduplication_and_reload() {
    use std::collections::BTreeSet;

    use hermes_evolve_core::config::EvolutionConfig;
    use hermes_evolve_ingest::dataset_builder::{EvalDataset, SyntheticDatasetBuilder};

    let rows = [
        ("alpha", "left"),
        ("beta", "left"),
        ("alpha", "right"),
        ("gamma", "right"),
        ("delta", " other "),
        ("epsilon", "other"),
        ("zeta", ""),
    ];
    let cases: Vec<Value> = rows
        .iter()
        .map(|(task_input, group)| {
            json!({
                "task_input": task_input,
                "expected_behavior": "rubric",
                "group": group,
            })
        })
        .collect();
    let payload = json!({"test_cases": cases}).to_string();
    let builder = SyntheticDatasetBuilder::new(EvolutionConfig::default());
    let generated = builder.generate_from_output(&payload).unwrap();
    let temporary = tempdir().unwrap();
    generated.save(temporary.path()).unwrap();
    let reloaded = EvalDataset::load(temporary.path()).unwrap();

    for dataset in [&generated, &reloaded] {
        let examples = dataset.all_examples();
        assert_eq!(examples.len(), 6);
        let groups: BTreeSet<&str> = examples
            .iter()
            .filter(|example| ["delta", "epsilon"].contains(&example.task_input.as_str()))
            .map(|example| example.group.as_str())
            .collect();
        assert_eq!(groups, BTreeSet::from(["other"]));

        let mut partitions: Vec<Vec<&str>> = [&dataset.train, &dataset.val, &dataset.holdout]
            .into_iter()
            .map(|split| {
                let mut tasks: Vec<&str> = split
                    .iter()
                    .map(|example| example.task_input.as_str())
                    .collect();
                tasks.sort_unstable();
                tasks
            })
            .collect();
        partitions.sort();
        assert_eq!(
            partitions,
            vec![
                vec!["alpha", "beta", "gamma"],
                vec!["delta", "epsilon"],
                vec!["zeta"],
            ]
        );
    }
}

#[test]
fn synthetic_invalid_group_is_not_silently_ungrouped() {
    use hermes_evolve_core::config::EvolutionConfig;
    use hermes_evolve_ingest::IngestError;
    use hermes_evolve_ingest::dataset_builder::SyntheticDatasetBuilder;

    let builder = SyntheticDatasetBuilder::new(EvolutionConfig::default());
    let payload = json!([{
        "task_input": "example",
        "expected_behavior": "rubric",
        "group": 0,
    }])
    .to_string();
    let error = builder
        .generate("fixture", "skill", Some(1), |_, _, _| Ok(payload.clone()))
        .unwrap_err();
    assert!(matches!(&error, IngestError::SyntheticDataset(_)));
    assert!(error.to_string().contains("group must be a string"));
}

fn near_limit_dataset(rows: usize, shared_words: usize) -> DatasetSplit {
    let base = (0..shared_words)
        .map(|index| format!("w{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let train: Vec<EvalExample> = (0..rows / 2)
        .map(|index| sample(&format!("{base} u{index}")))
        .collect();
    let holdout: Vec<EvalExample> = (rows / 2..rows)
        .map(|index| sample(&format!("{base} u{index}")))
        .collect();
    DatasetSplit {
        train,
        holdout,
        ..DatasetSplit::default()
    }
}

fn assert_leakage_audit_fails_closed(dataset: &DatasetSplit, message: &str) {
    let error = audit_leakage(dataset, NEAR_DUPLICATE_THRESHOLD).unwrap_err();
    assert!(matches!(&error, DatasetError::LimitExceeded(_)));
    assert!(
        error.to_string().contains(message),
        "unexpected audit error: {error}"
    );

    let findings = audit_leakage_default(dataset);
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].kind, KIND_AUDIT_ERROR);
    assert_eq!(leakage_errors(&findings).len(), 1);
}

#[test]
fn leakage_audit_fails_closed_when_near_pair_limit_is_exceeded() {
    let rows = 710usize;
    let comparisons = rows * (rows - 1) / 2;
    assert!(comparisons > MAX_NEAR_PAIRS);
    assert!(comparisons < MAX_NEAR_COMPARISONS);
    let dataset = near_limit_dataset(rows, 20);

    assert_leakage_audit_fails_closed(&dataset, "pair count");
    assert!(audit_leakage_default_checked(&dataset).is_err());
    assert!(!audit_dataset(&dataset).ok);
}

#[test]
fn leakage_audit_fails_closed_when_near_comparison_limit_is_exceeded() {
    let rows = 2002usize;
    assert!(rows * (rows - 1) / 2 > MAX_NEAR_COMPARISONS);
    // Nine shared tokens plus one unique token put two words in every prefix
    // while keeping each pair below the 0.9 similarity threshold, so the
    // comparison cap fires without any pair finding.
    let dataset = near_limit_dataset(rows, 9);

    assert_leakage_audit_fails_closed(&dataset, "comparison count");
}

#[test]
fn three_way_duplicate_reports_every_split_pair() {
    let dataset = DatasetSplit {
        train: vec![sample("shared task phrase")],
        val: vec![sample("shared task phrase")],
        holdout: vec![sample("shared task phrase")],
    };
    let findings = audit_leakage_default(&dataset);
    assert_eq!(findings.len(), 3);
    assert!(
        findings
            .iter()
            .all(|finding| finding.kind == "duplicate_input")
    );
    let keys: Vec<&str> = findings
        .iter()
        .map(|finding| finding.key.as_str())
        .collect();
    assert_eq!(
        keys,
        vec![
            "train:1 / val:1",
            "train:1 / holdout:1",
            "val:1 / holdout:1"
        ]
    );
    assert!(validate_dataset(&dataset).is_err());
}

#[test]
fn normalized_inputs_share_the_case_fold() {
    assert_eq!(
        normalized_input("Straße im Bericht"),
        normalized_input("STRASSE IM BERICHT")
    );
    let dataset = DatasetSplit {
        train: vec![sample("Straße im Bericht")],
        holdout: vec![sample("STRASSE IM BERICHT")],
        ..DatasetSplit::default()
    };
    let findings = audit_leakage_default(&dataset);
    assert_eq!(
        findings
            .iter()
            .filter(|finding| finding.kind == "duplicate_input")
            .count(),
        1
    );
}

#[test]
fn case_identifiers_link_related_examples() {
    let mut first = sample("first unrelated task");
    first.case_id = "case-7".to_owned();
    let mut second = sample("second unrelated task");
    second.case_id = "case-7".to_owned();
    let linked = link_related_default_checked(&[first, second]).unwrap();
    assert_eq!(linked[0].group, linked[1].group);
    assert!(!linked[0].group.is_empty());
    let split = split_examples(&linked, 0.5, 0.25, 0);
    assert_eq!(split.train.len(), 2);
}

#[test]
fn exact_target_and_label_sets_use_whole_strings() {
    assert_eq!(exact_target("  exact:17").unwrap(), "17");
    assert_eq!(
        exact_target(" \t json:{\"limit\":17}").unwrap(),
        "{\"limit\":17}"
    );
    let row = json!({
        "task_input": "label task",
        "expected": {"must_include": "free space", "must_avoid": "free"}
    });
    assert!(normalize_case(&row, "row:1").is_ok());
    let conflict = json!({
        "task_input": "label task",
        "expected": {"must_include": "free space", "must_avoid": "free space"}
    });
    assert!(normalize_case(&conflict, "row:2").is_err());
}

#[test]
fn checked_split_rejects_invalid_ratios() {
    let rows: Vec<EvalExample> = (0..8)
        .map(|index| sample(&format!("task {index}")))
        .collect();
    assert!(split_examples_checked(&rows, 0.5, 0.25, 0).is_ok());
    assert!(split_examples_checked(&rows, f64::NAN, 0.25, 0).is_err());
    assert!(split_examples_checked(&rows, -0.1, 0.25, 0).is_err());
    assert!(split_examples_checked(&rows, 0.8, 0.5, 0).is_err());
    let clamped = split_examples(&rows, f64::NAN, f64::INFINITY, 0);
    assert_eq!(clamped.len(), rows.len());
}

#[cfg(unix)]
#[test]
fn jsonl_io_refuses_symlinks_and_fifos() {
    use std::os::unix::fs::symlink;
    use std::process::Command;

    let dir = tempdir().unwrap();
    let target = dir.path().join("target.jsonl");
    let original = vec![sample("original task")];
    write_jsonl(&target, &original).unwrap();
    let before = fs::read_to_string(&target).unwrap();

    let link = dir.path().join("link.jsonl");
    symlink(&target, &link).unwrap();
    assert!(matches!(
        load_jsonl(&link),
        Err(DatasetError::Io(error)) if error.kind() == std::io::ErrorKind::InvalidInput
    ));
    assert!(write_jsonl(&link, &[sample("replacement task")]).is_err());
    assert_eq!(fs::read_to_string(&target).unwrap(), before);

    let real_dir = dir.path().join("real-dir");
    fs::create_dir(&real_dir).unwrap();
    write_jsonl(&real_dir.join("golden.jsonl"), &original).unwrap();
    let linked_dir = dir.path().join("linked-dir");
    symlink(&real_dir, &linked_dir).unwrap();
    assert!(load_dataset_dir(&linked_dir).is_err());

    let fifo = dir.path().join("events.jsonl");
    match Command::new("mkfifo").arg(&fifo).status() {
        Ok(status) if status.success() => {}
        _ => return,
    }
    assert!(matches!(
        load_jsonl(&fifo),
        Err(DatasetError::Io(error)) if error.kind() == std::io::ErrorKind::InvalidInput
    ));
    assert!(write_jsonl(&fifo, &original).is_err());
}

#[test]
fn jsonl_file_and_blank_line_bounds_fail_closed() {
    let dir = tempdir().unwrap();
    let oversized_file = dir.path().join("oversized-file.jsonl");
    fs::write(&oversized_file, "x".repeat(100)).unwrap();
    let options = JsonlLoadOptions {
        allow_empty: true,
        max_file_bytes: 32,
        ..JsonlLoadOptions::default()
    };
    assert!(matches!(
        load_jsonl_with_options(&oversized_file, &options),
        Err(DatasetError::LimitExceeded(_))
    ));

    let blank = dir.path().join("blank.jsonl");
    fs::write(&blank, "\n".repeat(MAX_BLANK_LINES + 1)).unwrap();
    let options = JsonlLoadOptions {
        allow_empty: true,
        ..JsonlLoadOptions::default()
    };
    let error = load_jsonl_with_options(&blank, &options).unwrap_err();
    assert!(matches!(&error, DatasetError::LimitExceeded(_)));
    assert!(error.to_string().contains("blank line"));
}
