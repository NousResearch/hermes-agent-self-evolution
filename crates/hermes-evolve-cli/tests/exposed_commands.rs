//! End-to-end contracts for commands that expose workspace libraries.
//!
//! Fixtures are synthetic and local: no credentials, remote endpoints, or real
//! transcripts are used.

#![allow(clippy::too_many_lines)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use hermes_evolve_cli::{ExitCode, parse_args, run};
use serde_json::{Map, Value, json};

const TARGET_SUITE: &str = r#"{
  "target": {
    "kind": "tool_description",
    "name": "synthetic_tool",
    "label": "target",
    "text": "Synthetic baseline tool description for validation.",
    "max_chars": 600,
    "max_growth": 1.0,
    "protected": []
  },
  "labels": {
    "target": "Synthetic baseline tool description for validation.",
    "other": "Synthetic alternative description."
  },
  "alternatives": {
    "other": "Synthetic alternative description."
  },
  "examples": [
    {"id": "synthetic-1", "request": "First synthetic request", "gold": "target"},
    {"id": "synthetic-2", "request": "Second synthetic request", "gold": "other"},
    {"id": "synthetic-3", "request": "Third synthetic request", "gold": "target"},
    {"id": "synthetic-4", "request": "Fourth synthetic request", "gold": "other"}
  ],
  "split": {"seed": 1, "train": 0.5, "val": 0.25}
}
"#;

const ROUTING_DATASET: &str = concat!(
    r#"{"id":"train-a","query":"organize synthetic alpha inventory","expected":"alpha-skill","split":"train","kind":"positive","decoy":null,"source":"fixture","notes":""}"#,
    "\n",
    r#"{"id":"train-b","query":"plan beta calendar entries","expected":"beta-skill","split":"train","kind":"positive","decoy":null,"source":"fixture","notes":""}"#,
    "\n",
    r#"{"id":"train-n","query":"weather forecast for tomorrow","expected":null,"split":"train","kind":"no_skill","decoy":null,"source":"fixture","notes":""}"#,
    "\n",
    r#"{"id":"dev-a","query":"alpha routing worksheet","expected":"alpha-skill","split":"dev","kind":"positive","decoy":null,"source":"fixture","notes":""}"#,
    "\n",
    r#"{"id":"dev-b","query":"beta reminder draft","expected":"beta-skill","split":"dev","kind":"positive","decoy":null,"source":"fixture","notes":""}"#,
    "\n",
    r#"{"id":"dev-n","query":"translate a short poem","expected":null,"split":"dev","kind":"no_skill","decoy":null,"source":"fixture","notes":""}"#,
    "\n",
    r#"{"id":"test-a","query":"alpha summary memo","expected":"alpha-skill","split":"test","kind":"positive","decoy":null,"source":"fixture","notes":""}"#,
    "\n",
    r#"{"id":"test-b","query":"beta budget table","expected":"beta-skill","split":"test","kind":"positive","decoy":null,"source":"fixture","notes":""}"#,
    "\n",
    r#"{"id":"test-n","query":"describe a photograph","expected":null,"split":"test","kind":"no_skill","decoy":null,"source":"fixture","notes":""}"#,
    "\n"
);

const SPLIT_INPUT: &str = concat!(
    r#"{"task_input":"draft a launch checklist","expected_behavior":"Provide a short launch checklist","group":"one","case_id":"split-1"}"#,
    "\n",
    r#"{"task_input":"summarize meeting notes","expected_behavior":"List the main meeting decisions","group":"two","case_id":"split-2"}"#,
    "\n",
    r#"{"task_input":"translate a welcome message","expected_behavior":"Return a translated welcome message","group":"three","case_id":"split-3"}"#,
    "\n",
    r#"{"task_input":"calculate a weekly budget","expected_behavior":"Show a weekly budget total","group":"four","case_id":"split-4"}"#,
    "\n",
    r#"{"task_input":"compare two travel routes","expected_behavior":"Compare the two routes briefly","group":"five","case_id":"split-5"}"#,
    "\n",
    r#"{"task_input":"outline a training agenda","expected_behavior":"Outline a one-hour training agenda","group":"six","case_id":"split-6"}"#,
    "\n",
    r#"{"task_input":"review a short story","expected_behavior":"Give two review notes for the story","group":"seven","case_id":"split-7"}"#,
    "\n",
    r#"{"task_input":"describe a garden plan","expected_behavior":"Describe a small garden plan","group":"eight","case_id":"split-8"}"#,
    "\n"
);

struct Outcome {
    code: i32,
    stdout: String,
    stderr: String,
}

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn invoke(args: &[&str]) -> Outcome {
    let owned: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = match parse_args(&owned) {
        Ok(cli) => run(&cli, &mut stdout, &mut stderr),
        Err(error) => {
            let exit = error.exit_code();
            let mut text = error.to_string().into_bytes();
            if !text.ends_with(b"\n") {
                text.push(b'\n');
            }
            if exit == ExitCode::Success {
                stdout = text;
            } else {
                stderr = text;
            }
            exit.code()
        }
    };
    Outcome {
        code,
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
    }
}

fn temp_dir() -> tempfile::TempDir {
    match tempfile::tempdir() {
        Ok(directory) => directory,
        Err(error) => panic!("failed to create temporary directory: {error}"),
    }
}

fn fixture_root(temp: &tempfile::TempDir) -> PathBuf {
    match temp.path().canonicalize() {
        Ok(path) => path,
        Err(_) => temp.path().to_path_buf(),
    }
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn write_fixture(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        assert!(
            std::fs::create_dir_all(parent).is_ok(),
            "failed to create fixture parent directory"
        );
    }
    assert!(
        std::fs::write(path, text).is_ok(),
        "failed to write fixture file"
    );
}

fn write_skill(root: &Path, directory: &str, name: &str, description: &str, body: &str) {
    let text = format!("---\nname: {name}\ndescription: {description}\n---\n\n{body}\n");
    write_fixture(&root.join(directory).join("SKILL.md"), &text);
}

fn write_routing_skills(root: &Path) {
    write_skill(
        root,
        "alpha-skill",
        "alpha-skill",
        "Synthetic alpha reference.",
        "Use alpha steps for synthetic alpha work.",
    );
    write_skill(
        root,
        "beta-skill",
        "beta-skill",
        "Alternative beta notes.",
        "Use beta steps for synthetic beta work.",
    );
}

fn write_library(root: &Path) {
    write_routing_skills(root);
    write_skill(
        root,
        "gamma-skill",
        "gamma-skill",
        "Synthetic gamma reference.",
        "Use alpha steps for synthetic alpha work.",
    );
}

fn parse_json(text: &str) -> Value {
    match serde_json::from_str(text) {
        Ok(value) => value,
        Err(error) => panic!("invalid JSON output: {error}\n{text}"),
    }
}

#[cfg(unix)]
fn make_symlink(target: &Path, link: &Path) {
    assert!(
        std::os::unix::fs::symlink(target, link).is_ok(),
        "failed to create fixture symlink"
    );
}

#[test]
fn help_lists_the_new_command_surface() {
    let help = invoke(&["--help"]);
    assert_eq!(help.code, 0);
    assert_eq!(help.stderr, "");
    for command in ["targets", "continuation", "routing", "monitor", "dataset"] {
        assert!(
            help.stdout.contains(command),
            "help output missing {command}: {}",
            help.stdout
        );
    }
}

#[test]
fn targets_forwarding_captures_output_and_maps_usage_errors() {
    let missing = invoke(&["targets"]);
    assert_eq!(missing.code, 2);
    assert_eq!(missing.stdout, "");
    assert!(missing.stderr.contains("suite"));

    let temp = temp_dir();
    let root = fixture_root(&temp);
    let missing_suite = root.join("missing-suite.json");
    let missing_text = path_text(&missing_suite);
    let refused = invoke(&["targets", missing_text.as_str()]);
    assert_eq!(refused.code, 2);
    assert_eq!(refused.stderr, "");
    assert!(refused.stdout.contains("\"decision\""));

    let suite = root.join("suite.json");
    write_fixture(&suite, TARGET_SUITE);
    let suite_text = path_text(&suite);
    let completed = invoke(&[
        "targets",
        "--mode",
        "offline",
        "--max-metric-calls",
        "250",
        suite_text.as_str(),
    ]);
    assert!(
        completed.code == 0 || completed.code == 1,
        "unexpected target exit code {}: {}",
        completed.code,
        completed.stderr
    );
    assert!(completed.stdout.contains("\"decision\""));
    let _ = parse_json(&completed.stdout);
}

#[test]
fn continuation_keeps_manifest_summary_and_delegates_commands() {
    let plain = invoke(&["continuation"]);
    assert_eq!(plain.code, 0);
    assert_eq!(plain.stderr, "");
    assert!(plain.stdout.contains("status: ok"));
    assert!(plain.stdout.contains("instances: 72"));

    let json = invoke(&["continuation", "--json"]);
    assert_eq!(json.code, 0);
    assert_eq!(json.stderr, "");
    let value = parse_json(&json.stdout);
    assert_eq!(value["status"].as_str(), Some("ok"));
    assert_eq!(value["instances"].as_u64(), Some(72));

    let delegated = invoke(&["continuation", "verify"]);
    assert_eq!(delegated.code, 0);
    assert!(delegated.stdout.contains("ok: 72 instances"));

    let unknown = invoke(&["continuation", "synthetic-unknown"]);
    assert_eq!(unknown.code, 2);
    assert!(unknown.stderr.contains("usage"));
}

#[test]
fn routing_exposes_catalog_evaluate_order_shortlist_and_benchmark() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let skills = root.join("skills");
    let dataset = root.join("routing.jsonl");
    write_routing_skills(&skills);
    write_fixture(&dataset, ROUTING_DATASET);
    let skills_text = path_text(&skills);
    let dataset_text = path_text(&dataset);

    let catalog = invoke(&[
        "--json",
        "routing",
        "catalog",
        "--skills",
        skills_text.as_str(),
    ]);
    assert_eq!(catalog.code, 0);
    assert_eq!(catalog.stderr, "");
    let catalog_value = parse_json(&catalog.stdout);
    assert_eq!(catalog_value["skills"].as_u64(), Some(2));

    let evaluate = invoke(&[
        "--json",
        "routing",
        "evaluate",
        "--skills",
        skills_text.as_str(),
        "--dataset",
        dataset_text.as_str(),
    ]);
    assert_eq!(evaluate.code, 0);
    assert_eq!(evaluate.stderr, "");
    let evaluate_value = parse_json(&evaluate.stdout);
    assert_eq!(evaluate_value["n"].as_u64(), Some(9));

    let order = invoke(&[
        "--json",
        "routing",
        "order",
        "--skills",
        skills_text.as_str(),
        "--dataset",
        dataset_text.as_str(),
    ]);
    assert_eq!(order.code, 0);
    assert_eq!(order.stderr, "");
    let order_value = parse_json(&order.stdout);
    assert_eq!(order_value["requests"].as_u64(), Some(9));
    assert_eq!(order_value["rows"].as_u64(), Some(36));

    let shortlist = invoke(&[
        "--json",
        "routing",
        "shortlist",
        "--skills",
        skills_text.as_str(),
        "--dataset",
        dataset_text.as_str(),
        "--k",
        "1",
    ]);
    assert_eq!(shortlist.code, 0);
    assert_eq!(shortlist.stderr, "");
    let shortlist_value = parse_json(&shortlist.stdout);
    assert_eq!(shortlist_value["k"].as_u64(), Some(1));
    assert_eq!(shortlist_value["n"].as_u64(), Some(9));

    let benchmark = invoke(&[
        "--json",
        "routing",
        "benchmark",
        "--skills",
        skills_text.as_str(),
        "--dataset",
        dataset_text.as_str(),
    ]);
    assert_eq!(benchmark.code, 0);
    assert_eq!(benchmark.stderr, "");
    let benchmark_value = parse_json(&benchmark.stdout);
    assert_eq!(benchmark_value["catalog"]["skills"].as_u64(), Some(2));
    assert!(benchmark_value["ablations"].is_object());

    let missing = invoke(&[
        "routing",
        "evaluate",
        "--skills",
        skills_text.as_str(),
        "--dataset",
        path_text(&root.join("missing.jsonl")).as_str(),
    ]);
    assert_eq!(missing.code, 1);
    assert!(missing.stderr.contains("not found"));
}

#[test]
fn routing_evaluate_scores_and_screens_recorded_predictions() -> TestResult<()> {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let skills = root.join("skills");
    let data = root.join("routing.jsonl");
    write_routing_skills(&skills);
    write_fixture(&data, ROUTING_DATASET);

    let catalog = hermes_evolve_routing::catalog::SkillCatalog::from_skills_dir(&skills)?;
    let dataset = hermes_evolve_routing::dataset::RoutingDataset::load(&data)?;
    let held = dataset.split("test");
    let rows: Vec<Value> = held
        .examples
        .iter()
        .map(|example| {
            json!({
                "id": example.id,
                "output": example.expected.clone().unwrap_or("NONE".to_owned()),
                "arm": "a",
                "model": "m",
                "dataset": held.digest(),
                "catalog": catalog.digest(),
            })
        })
        .collect();
    let predictions = root.join("pred.jsonl");
    let write_rows = |rows: &[Value]| -> TestResult<()> {
        let text = rows
            .iter()
            .map(|row| Ok(format!("{}\n", serde_json::to_string(row)?)))
            .collect::<Result<Vec<String>, Box<dyn std::error::Error>>>()?
            .join("");
        write_fixture(&predictions, &text);
        Ok(())
    };

    let skills_text = path_text(&skills);
    let dataset_text = path_text(&data);
    let predictions_text = path_text(&predictions);
    write_rows(&rows)?;
    let outcome = invoke(&[
        "--json",
        "routing",
        "evaluate",
        "--skills",
        skills_text.as_str(),
        "--dataset",
        dataset_text.as_str(),
        "--predictions",
        predictions_text.as_str(),
    ]);
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    let report = parse_json(&outcome.stdout);
    assert_eq!(report["n"].as_u64(), Some(3));
    assert_eq!(report["accuracy"].as_f64(), Some(1.0));
    assert_eq!(
        report["replay"],
        json!({"dataset_bound": true, "catalog_bound": true, "arm": "a", "model": "m"})
    );

    let edit_last = |change: &Value| -> Vec<Value> {
        let mut edited = rows.clone();
        if let (Some(row), Some(object)) = (edited.last_mut(), change.as_object()) {
            for (key, value) in object {
                if let Some(entry) = row.as_object_mut() {
                    entry.insert(key.clone(), value.clone());
                }
            }
        }
        edited
    };
    for (change, why) in [
        (json!({"dataset": "0".repeat(64)}), "dataset"),
        (json!({"catalog": "0".repeat(16)}), "catalog"),
        (json!({"arm": "b"}), "arms"),
        (json!({"model": "n"}), "model"),
        (json!({"requested": "n"}), "model"),
    ] {
        write_rows(&edit_last(&change))?;
        let outcome = invoke(&[
            "--json",
            "routing",
            "evaluate",
            "--skills",
            skills_text.as_str(),
            "--dataset",
            dataset_text.as_str(),
            "--predictions",
            predictions_text.as_str(),
        ]);
        assert_eq!(outcome.code, 2);
        assert_eq!(outcome.stdout, "");
        assert!(outcome.stderr.contains(why), "{}", outcome.stderr);
    }
    for field in ["dataset", "catalog", "arm", "model"] {
        let mut edited = rows.clone();
        if let Some(row) = edited.last_mut()
            && let Some(object) = row.as_object_mut()
        {
            object.remove(field);
        }
        write_rows(&edited)?;
        let outcome = invoke(&[
            "--json",
            "routing",
            "evaluate",
            "--skills",
            skills_text.as_str(),
            "--dataset",
            dataset_text.as_str(),
            "--predictions",
            predictions_text.as_str(),
        ]);
        assert_eq!(outcome.code, 2);
        assert_eq!(outcome.stdout, "");
        assert!(outcome.stderr.contains(field), "{}", outcome.stderr);
    }
    Ok(())
}

#[test]
fn monitor_exposes_inventory_duplicates_inspect_snapshots_and_portable() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let library = root.join("library");
    write_library(&library);
    let library_text = path_text(&library);

    let inventory = invoke(&[
        "--json",
        "monitor",
        "inventory",
        "--root",
        library_text.as_str(),
    ]);
    assert_eq!(inventory.code, 0);
    assert_eq!(inventory.stderr, "");
    let inventory_value = parse_json(&inventory.stdout);
    assert_eq!(inventory_value["skills"].as_array().map_or(0, Vec::len), 3);

    let duplicates = invoke(&[
        "--json",
        "monitor",
        "duplicates",
        "--root",
        library_text.as_str(),
    ]);
    assert_eq!(duplicates.code, 0);
    assert_eq!(duplicates.stderr, "");
    let duplicate_value = parse_json(&duplicates.stdout);
    assert_eq!(
        duplicate_value["exact_body"].as_array().map_or(0, Vec::len),
        1
    );

    let run_dir = root
        .join("output")
        .join("alpha-skill")
        .join("20260101_000000");
    write_fixture(
        &run_dir.join("metrics.json"),
        "{\"status\":\"no_change\",\"skill_name\":\"alpha-skill\"}\n",
    );
    write_fixture(
        &run_dir.join("baseline_skill.md"),
        "Use alpha steps for synthetic alpha work.\n",
    );
    write_fixture(
        &run_dir.join("evolved_skill.md"),
        "Use alpha steps for synthetic alpha work.\n",
    );
    write_fixture(&run_dir.join("skill.diff"), "synthetic diff\n");
    let run_text = path_text(&run_dir);
    let inspect = invoke(&[
        "--json",
        "monitor",
        "inspect",
        "--run-dir",
        run_text.as_str(),
    ]);
    assert_eq!(inspect.code, 0);
    assert_eq!(inspect.stderr, "");
    let inspect_value = parse_json(&inspect.stdout);
    assert_eq!(inspect_value["status"].as_str(), Some("no_change"));

    let first_snapshot = root.join("snapshot-one.json");
    let first_text = path_text(&first_snapshot);
    let first = invoke(&[
        "monitor",
        "snapshot",
        "--root",
        library_text.as_str(),
        "--out",
        first_text.as_str(),
    ]);
    assert_eq!(first.code, 0);
    assert_eq!(first.stderr, "");
    assert!(first_snapshot.is_file());

    write_skill(
        &library,
        "alpha-skill",
        "alpha-skill",
        "Synthetic alpha reference.",
        "Use revised alpha steps for synthetic alpha work.",
    );
    let second_snapshot = root.join("snapshot-two.json");
    let second_text = path_text(&second_snapshot);
    let second = invoke(&[
        "monitor",
        "snapshot",
        "--root",
        library_text.as_str(),
        "--out",
        second_text.as_str(),
    ]);
    assert_eq!(second.code, 0);
    assert_eq!(second.stderr, "");

    let diff = invoke(&[
        "--json",
        "monitor",
        "diff-snapshots",
        "--current",
        second_text.as_str(),
        "--previous",
        first_text.as_str(),
    ]);
    assert_eq!(diff.code, 0);
    assert_eq!(diff.stderr, "");
    let diff_value = parse_json(&diff.stdout);
    assert_eq!(diff_value["changed"].as_array().map_or(0, Vec::len), 1);

    let portable_path = root.join("summary.md");
    let portable_text = path_text(&portable_path);
    let portable = invoke(&[
        "monitor",
        "portable",
        "--root",
        library_text.as_str(),
        "--out",
        portable_text.as_str(),
        "--format",
        "markdown",
        "--title",
        "Synthetic library summary",
    ]);
    assert_eq!(portable.code, 0);
    assert_eq!(portable.stderr, "");
    assert!(portable_path.is_file());
    let portable_body = std::fs::read_to_string(&portable_path).unwrap_or_default();
    assert!(portable_body.contains("Synthetic library summary"));

    let missing = invoke(&[
        "monitor",
        "inventory",
        "--root",
        path_text(&root.join("missing-root")).as_str(),
    ]);
    assert_eq!(missing.code, 1);
    assert!(missing.stderr.contains("not found"));

    #[cfg(unix)]
    {
        let linked_root = root.join("linked-library");
        make_symlink(&library, &linked_root);
        let linked = invoke(&[
            "monitor",
            "inventory",
            "--root",
            path_text(&linked_root).as_str(),
        ]);
        assert_eq!(linked.code, 1);
        assert!(linked.stderr.contains("refusing symlink"));
    }
}

#[test]
fn dataset_audits_and_splits_bounded_jsonl_inputs() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let dataset_dir = root.join("dataset");
    write_fixture(
        &dataset_dir.join("train.jsonl"),
        concat!(
            r#"{"task_input":"plan synthetic alpha work","expected_behavior":"Return a synthetic alpha plan","difficulty":"easy","category":"alpha","source":"fixture","group":"alpha-train","case_id":"case-alpha-train"}"#,
            "\n",
            r#"{"task_input":"review synthetic beta notes","expected_behavior":"Return synthetic beta review notes","difficulty":"medium","category":"beta","source":"fixture","group":"beta-train","case_id":"case-beta-train"}"#,
            "\n"
        ),
    );
    write_fixture(
        &dataset_dir.join("val.jsonl"),
        concat!(
            r#"{"task_input":"summarize a weather forecast","expected_behavior":"Summarize the forecast briefly","difficulty":"easy","category":"weather","source":"fixture","group":"weather-val","case_id":"case-weather-val"}"#,
            "\n"
        ),
    );
    write_fixture(
        &dataset_dir.join("holdout.jsonl"),
        concat!(
            r#"{"task_input":"translate a short poem","expected_behavior":"Provide a translated poem","difficulty":"hard","category":"language","source":"fixture","group":"poem-holdout","case_id":"case-poem-holdout"}"#,
            "\n"
        ),
    );
    let dataset_text = path_text(&dataset_dir);
    let audit = invoke(&["--json", "dataset", "audit", dataset_text.as_str()]);
    assert_eq!(audit.code, 0);
    assert_eq!(audit.stderr, "");
    let audit_value = parse_json(&audit.stdout);
    assert_eq!(audit_value["ok"].as_bool(), Some(true));
    assert_eq!(audit_value["splits"]["train"].as_u64(), Some(2));
    assert_eq!(audit_value["splits"]["val"].as_u64(), Some(1));
    assert_eq!(audit_value["splits"]["holdout"].as_u64(), Some(1));

    let input = root.join("split-input.jsonl");
    write_fixture(&input, SPLIT_INPUT);
    let input_text = path_text(&input);
    let output = root.join("split-output");
    let output_text = path_text(&output);
    let split = invoke(&[
        "--json",
        "dataset",
        "split",
        input_text.as_str(),
        "--out",
        output_text.as_str(),
        "--seed",
        "7",
    ]);
    assert_eq!(split.code, 0);
    assert_eq!(split.stderr, "");
    let split_value = parse_json(&split.stdout);
    let total = split_value["splits"]["train"]
        .as_u64()
        .unwrap_or(0)
        .saturating_add(split_value["splits"]["val"].as_u64().unwrap_or(0))
        .saturating_add(split_value["splits"]["holdout"].as_u64().unwrap_or(0));
    assert_eq!(total, 8);
    for name in ["train.jsonl", "val.jsonl", "holdout.jsonl"] {
        assert!(output.join(name).is_file(), "missing split file {name}");
    }

    let invalid = root.join("invalid.jsonl");
    write_fixture(&invalid, "not-json\n");
    let invalid_text = path_text(&invalid);
    let rejected = invoke(&["dataset", "audit", invalid_text.as_str()]);
    assert_eq!(rejected.code, 1);
    assert!(rejected.stderr.contains("invalid JSON"));

    let bad_ratios = invoke(&[
        "dataset",
        "split",
        input_text.as_str(),
        "--out",
        path_text(&root.join("bad-split")).as_str(),
        "--train-ratio",
        "0.9",
        "--val-ratio",
        "0.3",
    ]);
    assert_eq!(bad_ratios.code, 2);
    assert!(bad_ratios.stderr.contains("--train-ratio"));

    #[cfg(unix)]
    {
        let linked = root.join("linked-input.jsonl");
        make_symlink(&input, &linked);
        let refused = invoke(&["dataset", "audit", path_text(&linked).as_str()]);
        assert_eq!(refused.code, 1);
        assert!(refused.stderr.contains("refusing symlink"));
    }
}

#[test]
fn dataset_audit_previous_exposure_is_directional_and_private() {
    use hermes_evolve_dataset::io::save_dataset;
    use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};

    let temp = temp_dir();
    let old = fixture_root(&temp).join("old");
    let new = fixture_root(&temp).join("new");
    let mut private = EvalExample::new("private text", "rubric");
    private.group = "secret-family".to_owned();
    let mut development = EvalExample::new("development", "rubric");
    development.case_id = "private-id".to_owned();
    let previous = DatasetSplit {
        train: vec![private],
        val: vec![development],
        holdout: vec![EvalExample::new("retained", "rubric")],
    };
    assert!(save_dataset(&old, &previous).is_ok());
    let mut current = DatasetSplit {
        train: vec![EvalExample::new("other", "rubric")],
        val: vec![EvalExample::new("check", "rubric")],
        holdout: vec![EvalExample::new("retained", "rubric")],
    };
    assert!(save_dataset(&new, &current).is_ok());
    let old_text = path_text(&old);
    let new_text = path_text(&new);

    let clean = invoke(&[
        "--json",
        "dataset",
        "audit",
        new_text.as_str(),
        "--previous",
        old_text.as_str(),
    ]);
    assert_eq!(clean.code, 0);
    assert_eq!(clean.stderr, "");
    let clean_report = parse_json(&clean.stdout);
    assert_eq!(clean_report["ok"].as_bool(), Some(true));
    assert_eq!(clean_report["previous_exposure"], serde_json::json!([]));

    let mut variant = EvalExample::new("variant", "rubric");
    variant.group = "secret-family".to_owned();
    let mut reworded = EvalExample::new("reworded", "rubric");
    reworded.case_id = "private-id".to_owned();
    current.holdout.extend([
        EvalExample::new("PRIVATE text!", "rubric"),
        variant,
        reworded,
    ]);
    assert!(save_dataset(&new, &current).is_ok());
    let ordinary = invoke(&["--json", "dataset", "audit", new_text.as_str()]);
    assert_eq!(ordinary.code, 0);
    assert!(
        parse_json(&ordinary.stdout)
            .get("previous_exposure")
            .is_none()
    );

    let exposed = invoke(&[
        "--json",
        "dataset",
        "audit",
        new_text.as_str(),
        "--previous",
        old_text.as_str(),
    ]);
    assert_eq!(exposed.code, 1);
    assert_eq!(exposed.stderr, "");
    assert!(!exposed.stdout.to_lowercase().contains("private"));
    assert!(!exposed.stdout.contains("secret-family"));
    let report = parse_json(&exposed.stdout);
    assert_eq!(report["ok"].as_bool(), Some(false));
    assert!(report.get("splits").is_some());
    assert!(report.get("leakage").is_some());
    assert_eq!(
        report["previous_exposure"],
        serde_json::json!([
            {"holdout": 2, "previous": "train:1", "kind": "task"},
            {"holdout": 3, "previous": "train:1", "kind": "group"},
            {"holdout": 4, "previous": "val:1", "kind": "id"},
        ])
    );
}

#[test]
fn dataset_audit_previous_requires_evidence_not_row_positions() {
    use hermes_evolve_dataset::io::save_dataset;
    use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};

    let temp = temp_dir();
    let old = fixture_root(&temp).join("old");
    let new = fixture_root(&temp).join("new");
    let mut past = EvalExample::new("past", "rubric");
    past.group = "linked:0:".to_owned();
    let previous = DatasetSplit {
        train: vec![past],
        ..DatasetSplit::default()
    };
    assert!(save_dataset(&old, &previous).is_ok());
    let mut independent = EvalExample::new("independent", "rubric");
    independent.group = "linked:0:".to_owned();
    let mut current = DatasetSplit {
        train: vec![EvalExample::new("fresh", "rubric")],
        holdout: vec![independent],
        ..DatasetSplit::default()
    };
    assert!(save_dataset(&new, &current).is_ok());
    let old_text = path_text(&old);
    let new_text = path_text(&new);

    let clean = invoke(&[
        "--json",
        "dataset",
        "audit",
        new_text.as_str(),
        "--previous",
        old_text.as_str(),
    ]);
    assert_eq!(clean.code, 0);
    assert_eq!(clean.stderr, "");
    assert_eq!(
        parse_json(&clean.stdout)["previous_exposure"],
        serde_json::json!([])
    );

    assert!(std::fs::remove_file(old.join("val.jsonl")).is_ok());
    let old_train = path_text(&old.join("train.jsonl"));
    for invalid in [old_text.as_str(), old_train.as_str()] {
        let rejected = invoke(&[
            "--json",
            "dataset",
            "audit",
            new_text.as_str(),
            "--previous",
            invalid,
        ]);
        assert_eq!(rejected.code, 1);
        assert_eq!(rejected.stdout, "");
        assert_ne!(rejected.stderr, "");
    }

    assert!(save_dataset(&old, &DatasetSplit::default()).is_ok());
    let empty = invoke(&[
        "--json",
        "dataset",
        "audit",
        new_text.as_str(),
        "--previous",
        old_text.as_str(),
    ]);
    assert_eq!(empty.code, 1);
    assert!(empty.stderr.contains("History audit needs"));

    let previous = DatasetSplit {
        train: vec![EvalExample::new("past", "rubric")],
        ..DatasetSplit::default()
    };
    assert!(save_dataset(&old, &previous).is_ok());
    current.holdout.clear();
    assert!(save_dataset(&new, &current).is_ok());
    let no_holdout = invoke(&[
        "--json",
        "dataset",
        "audit",
        new_text.as_str(),
        "--previous",
        old_text.as_str(),
    ]);
    assert_eq!(no_holdout.code, 1);
    assert!(no_holdout.stderr.contains("History audit needs"));
}

#[test]
fn dataset_history_audit_never_substitutes_a_rebuilt_holdout() {
    use hermes_evolve_dataset::io::save_dataset;
    use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};

    let temp = temp_dir();
    let root = fixture_root(&temp);
    let old = root.join("old");
    let previous = DatasetSplit {
        train: vec![EvalExample::new("prior", "rubric")],
        ..DatasetSplit::default()
    };
    assert!(save_dataset(&old, &previous).is_ok());
    let old_text = path_text(&old);

    for missing in ["train", "val", "holdout"] {
        let new = root.join(format!("current-{missing}"));
        let current = DatasetSplit {
            holdout: vec![EvalExample::new("prior", "rubric")],
            ..DatasetSplit::default()
        };
        assert!(save_dataset(&new, &current).is_ok());
        let golden = new.join("golden.jsonl");
        let mut fresh = String::new();
        for index in 0..12 {
            let _ = writeln!(
                fresh,
                "{{\"task_input\":\"fresh topic {index}\",\"expected_behavior\":\"rubric\"}}"
            );
        }
        write_fixture(&golden, &fresh);
        let new_text = path_text(&new);

        let exposed = invoke(&[
            "--json",
            "dataset",
            "audit",
            new_text.as_str(),
            "--previous",
            old_text.as_str(),
        ]);
        assert_eq!(exposed.code, 1);
        assert_eq!(exposed.stderr, "");
        assert_eq!(parse_json(&exposed.stdout)["ok"].as_bool(), Some(false));

        assert!(std::fs::remove_file(new.join(format!("{missing}.jsonl"))).is_ok());
        let ambiguous = invoke(&[
            "--json",
            "dataset",
            "audit",
            new_text.as_str(),
            "--previous",
            old_text.as_str(),
        ]);
        assert_eq!(ambiguous.code, 1);
        assert_eq!(ambiguous.stdout, "");
        assert!(
            ambiguous.stderr.contains(&format!("{missing}.jsonl")),
            "{}",
            ambiguous.stderr
        );

        let golden_text = path_text(&golden);
        let explicit = invoke(&[
            "--json",
            "dataset",
            "audit",
            golden_text.as_str(),
            "--previous",
            old_text.as_str(),
        ]);
        assert_eq!(explicit.code, 0, "{}", explicit.stderr);
        assert_eq!(explicit.stderr, "");

        let ordinary = invoke(&["--json", "dataset", "audit", new_text.as_str()]);
        assert_eq!(ordinary.code, 0, "{}", ordinary.stderr);
        assert_eq!(ordinary.stderr, "");

        let Ok(entries) = std::fs::read_dir(&new) else {
            panic!("failed to read fixture directory {}", new.display());
        };
        for entry in entries {
            let Ok(entry) = entry else {
                panic!("failed to read fixture entry in {}", new.display());
            };
            let path = entry.path();
            if path != golden {
                assert!(std::fs::remove_file(&path).is_ok());
            }
        }
        let golden_only = invoke(&[
            "--json",
            "dataset",
            "audit",
            new_text.as_str(),
            "--previous",
            old_text.as_str(),
        ]);
        assert_eq!(golden_only.code, 0, "{}", golden_only.stderr);
        assert_eq!(golden_only.stderr, "");
    }
}

#[test]
fn dataset_history_audit_does_not_silently_ignore_first_history() {
    use hermes_evolve_dataset::io::save_dataset;
    use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};

    let temp = temp_dir();
    let root = fixture_root(&temp);
    let old = root.join("old");
    let other = root.join("other");
    let new = root.join("new");
    assert!(
        save_dataset(
            &old,
            &DatasetSplit {
                train: vec![EvalExample::new("seen", "rubric")],
                ..DatasetSplit::default()
            },
        )
        .is_ok()
    );
    assert!(
        save_dataset(
            &other,
            &DatasetSplit {
                train: vec![EvalExample::new("unrelated", "rubric")],
                ..DatasetSplit::default()
            },
        )
        .is_ok()
    );
    assert!(
        save_dataset(
            &new,
            &DatasetSplit {
                holdout: vec![EvalExample::new("seen", "rubric")],
                ..DatasetSplit::default()
            },
        )
        .is_ok()
    );
    let old_text = path_text(&old);
    let other_text = path_text(&other);
    let new_text = path_text(&new);
    let repeated = invoke(&[
        "--json",
        "dataset",
        "audit",
        new_text.as_str(),
        "--previous",
        old_text.as_str(),
        "--previous",
        other_text.as_str(),
    ]);
    assert_eq!(repeated.code, 2);
    assert_eq!(repeated.stdout, "");
    assert!(
        repeated.stderr.contains("--previous"),
        "{}",
        repeated.stderr
    );
}

#[cfg(unix)]
#[test]
fn targets_refuses_symlinked_input_and_output_components() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let source_dir = root.join("suites");
    let suite = source_dir.join("suite.json");
    write_fixture(&suite, TARGET_SUITE);
    let suite_text = path_text(&suite);
    let real_out = root.join("real-output");
    assert!(
        std::fs::create_dir_all(&real_out).is_ok(),
        "failed to create fixture output directory"
    );

    let linked_suite = root.join("linked-suite.json");
    make_symlink(&suite, &linked_suite);
    let refused = invoke(&["targets", path_text(&linked_suite).as_str()]);
    assert_eq!(refused.code, 1);
    assert!(
        refused.stderr.contains("refusing symlink"),
        "{}",
        refused.stderr
    );

    let linked_source_dir = root.join("linked-suites");
    make_symlink(&source_dir, &linked_source_dir);
    let through_parent = linked_source_dir.join("suite.json");
    let refused = invoke(&["targets", path_text(&through_parent).as_str()]);
    assert_eq!(refused.code, 1);
    assert!(
        refused.stderr.contains("refusing symlink"),
        "{}",
        refused.stderr
    );

    let linked_out = root.join("linked-output");
    make_symlink(&real_out, &linked_out);
    let refused = invoke(&[
        "targets",
        "--mode",
        "offline",
        "--max-metric-calls",
        "250",
        suite_text.as_str(),
        "--out",
        path_text(&linked_out).as_str(),
    ]);
    assert_eq!(refused.code, 1);
    assert!(
        refused.stderr.contains("refusing symlink"),
        "{}",
        refused.stderr
    );

    let linked_out_parent = root.join("linked-output-parent");
    make_symlink(&real_out, &linked_out_parent);
    let out_through_parent = linked_out_parent.join("fresh-run");
    let refused = invoke(&[
        "targets",
        "--mode",
        "offline",
        "--max-metric-calls",
        "250",
        suite_text.as_str(),
        "--out",
        path_text(&out_through_parent).as_str(),
    ]);
    assert_eq!(refused.code, 1);
    assert!(
        refused.stderr.contains("refusing symlink"),
        "{}",
        refused.stderr
    );
}

#[cfg(unix)]
#[test]
fn continuation_refuses_symlinked_report_and_run_components() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let input_dir = root.join("continuation-input");
    let results = input_dir.join("results.jsonl");
    write_fixture(&results, "");

    let linked_results = root.join("linked-results.jsonl");
    make_symlink(&results, &linked_results);
    let refused = invoke(&[
        "continuation",
        "report",
        path_text(&linked_results).as_str(),
    ]);
    assert_eq!(refused.code, 2);
    assert!(
        refused.stderr.contains("refusing symlink"),
        "{}",
        refused.stderr
    );

    let linked_input_dir = root.join("linked-continuation-input");
    make_symlink(&input_dir, &linked_input_dir);
    let through_parent = linked_input_dir.join("results.jsonl");
    let refused = invoke(&[
        "continuation",
        "report",
        path_text(&through_parent).as_str(),
    ]);
    assert_eq!(refused.code, 2);
    assert!(
        refused.stderr.contains("refusing symlink"),
        "{}",
        refused.stderr
    );

    let model = hermes_evolve_continuation::runner::ALLOWED_MODELS[1];
    let real_run = root.join("real-run-output");
    assert!(
        std::fs::create_dir_all(&real_run).is_ok(),
        "failed to create fixture run directory"
    );

    let linked_out = root.join("linked-run.jsonl");
    make_symlink(&real_run, &linked_out);
    let refused = invoke(&[
        "continuation",
        "run",
        "--provider",
        "ollama",
        "--model",
        model,
        "--max-calls",
        "1",
        "--out",
        path_text(&linked_out).as_str(),
    ]);
    assert_eq!(refused.code, 2);
    assert!(
        refused.stderr.contains("refusing symlink"),
        "{}",
        refused.stderr
    );

    let linked_run_parent = root.join("linked-run-parent");
    make_symlink(&real_run, &linked_run_parent);
    let out_through_parent = linked_run_parent.join("fresh.jsonl");
    let refused = invoke(&[
        "continuation",
        "run",
        "--provider",
        "ollama",
        "--model",
        model,
        "--max-calls",
        "1",
        "--out",
        path_text(&out_through_parent).as_str(),
    ]);
    assert_eq!(refused.code, 2);
    assert!(
        refused.stderr.contains("refusing symlink"),
        "{}",
        refused.stderr
    );
}

const SHARED_LEARNED: &str = "Read CONTRIBUTING.md before any commit. Give the commit subject a type and a scope, keep it under seventy characters, and add one changelog line under Unreleased for every change a user can see.";
const SHARED_UNRELATED: &str = "Water the ferns on Monday and Friday mornings. Turn each clay container a quarter turn, keep the soil damp without soaking anything, and wipe dust from the broad leaves using soft cloth monthly.";
const SHARED_REMINDER: &str = "Read CONTRIBUTING.md before you commit.";

fn shared_digest(text: &str) -> String {
    hermes_evolve_verification::harness::sha256(text.as_bytes())
}

fn shared_write(path: &Path, value: &Value) -> TestResult<String> {
    let text = serde_json::to_string(value)?;
    write_fixture(path, &text);
    Ok(shared_digest(&text))
}

fn shared_families(start: u64, count: u64) -> Value {
    let mut families = Map::new();
    for offset in 0..count {
        let index = start + offset;
        let mut members = Map::new();
        members.insert(format!("t{index}"), json!(["new"]));
        families.insert(format!("f{index}"), Value::Object(members));
    }
    Value::Object(families)
}

fn shared_plan(
    learned: &str,
    unrelated: &str,
    reminder: &str,
    tasks: &str,
    matched: &str,
    families: &Value,
) -> Value {
    json!({
        "tasks_sha256": tasks,
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "matched_sha256": matched,
        "base_sha256": "e".repeat(64),
        "arms": {
            "learned": learned,
            "unrelated": unrelated,
            "reminder": reminder,
            "absent": null,
        },
        "terms": ["CONTRIBUTING.md", "changelog"],
        "learned_from": ["seen"],
        "families": families,
        "repeats": 1,
        "max_requests": 20,
        "max_attempts": 2,
        "min_gain_points": 10,
        "attempt_ledger": true,
    })
}

/// Build a campaign whose confirmation panel has nine independent origins,
/// the fewest that can reach 1/400, and return its contract digest.
fn shared_campaign(root: &Path) -> TestResult<String> {
    let mut family_origins = Map::new();
    family_origins.insert("seen".to_owned(), json!(["repo-seen"]));
    for index in 0..15_u64 {
        family_origins.insert(format!("f{index}"), json!([format!("repo-f{index}")]));
    }
    let mut matched_origins = Map::new();
    for index in 0..6_u64 {
        matched_origins.insert(format!("prior-t{index}"), json!(["repo-prior"]));
    }
    let mut rivals = Vec::new();
    for (name, word) in [("alpha", "seventy"), ("beta", "sixty")] {
        let here = root.join(name);
        std::fs::create_dir_all(&here)?;
        let learned = SHARED_LEARNED.replace("seventy", word);
        let learned_sha = shared_digest(&learned);
        let unrelated_sha = shared_digest(SHARED_UNRELATED);
        let reminder_sha = shared_digest(SHARED_REMINDER);
        let texts = json!({
            "learned": learned,
            "unrelated": SHARED_UNRELATED,
            "reminder": SHARED_REMINDER,
        });
        let mut scenarios = Map::new();
        for index in 0..6_u64 {
            scenarios.insert(format!("prior-t{index}"), json!(["old", "new"]));
        }
        let matched_plan = json!({
            "tasks_sha256": "8".repeat(64),
            "grader_sha256": "b".repeat(64),
            "settings_sha256": "c".repeat(64),
            "gate_sha256": "d".repeat(64),
            "arms": {
                "candidate": learned_sha.clone(),
                "current": "2".repeat(64),
                "absent": null,
                "handwritten": "3".repeat(64),
            },
            "scenarios": Value::Object(scenarios),
        });
        let matched_plan_sha = shared_write(&here.join("matched-plan.json"), &matched_plan)?;
        let matched = json!({
            "decision": "clears",
            "plan_sha256": matched_plan_sha,
        });
        let matched_sha = shared_write(&here.join("matched.json"), &matched)?;
        let select = shared_plan(
            &learned_sha,
            &unrelated_sha,
            &reminder_sha,
            &shared_digest("select"),
            &matched_sha,
            &shared_families(0, 6),
        );
        let confirm = shared_plan(
            &learned_sha,
            &unrelated_sha,
            &reminder_sha,
            &shared_digest("confirm"),
            &matched_sha,
            &shared_families(6, 9),
        );
        let select_sha = shared_write(&here.join("select.json"), &select)?;
        let confirm_sha = shared_write(&here.join("confirm.json"), &confirm)?;
        shared_write(&here.join("texts.json"), &texts)?;
        rivals.push(json!({
            "name": name,
            "select_sha256": select_sha,
            "confirm_sha256": confirm_sha,
        }));
    }
    let campaign = json!({
        "rivals": Value::Array(rivals),
        "origins": {
            "families": Value::Object(family_origins),
            "matched_tasks": Value::Object(matched_origins),
        },
    });
    let campaign_sha = shared_write(&root.join("campaign.json"), &campaign)?;
    let contract = json!({
        "campaign_sha256": campaign_sha,
        "promotion_attempts": 20,
    });
    shared_write(&root.join("shared-confirmation.json"), &contract)
}

#[test]
fn verify_forwards_a_ready_shared_confirmation_contract() -> TestResult {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let campaign = root.join("ready-campaign");
    let contract = shared_campaign(&campaign)?;
    let campaign_text = path_text(&campaign);
    let outcome = invoke(&[
        "verify",
        "shared-confirmation",
        "check",
        campaign_text.as_str(),
        "--contract-sha256",
        contract.as_str(),
    ]);
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    let report = parse_json(&outcome.stdout);
    assert_eq!(report["decision"], json!("ready"));
    assert_eq!(report["cutoff"], json!("1/400"));
    Ok(())
}

#[test]
fn verify_forwards_shared_confirmation_contracts() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let campaign = root.join("campaign");
    write_fixture(&campaign.join("shared-confirmation.json"), "{}");
    let contract = "0".repeat(64);
    let campaign_text = path_text(&campaign);
    let outcome = invoke(&[
        "verify",
        "shared-confirmation",
        "check",
        campaign_text.as_str(),
        "--contract-sha256",
        contract.as_str(),
    ]);
    assert_eq!(outcome.code, 2);
    assert!(
        outcome.stderr.contains("contract digest mismatch"),
        "{}",
        outcome.stderr
    );
}

#[test]
fn verify_forwards_campaign_usage_totals() -> TestResult<()> {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let campaign = root.join("usage-campaign");
    let contract = shared_campaign(&campaign)?;
    let campaign_text = path_text(&campaign);
    let outcome = invoke(&[
        "verify",
        "campaign-usage",
        campaign_text.as_str(),
        contract.as_str(),
    ]);
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    assert_eq!(outcome.stderr, "");
    let report = parse_json(&outcome.stdout);
    assert_eq!(
        report["scope"],
        json!("recorded runs and requests only; no money, and not permission to apply")
    );
    assert_eq!(report["total"]["runs"], json!(0));
    assert_eq!(report["total"]["relaunches"], json!(0));
    assert_eq!(report["total"]["unfinished_runs"], json!(0));
    assert_eq!(report["total"]["requests_known"], json!(0));
    assert_eq!(report["total"]["over_cap_runs"], json!(0));
    assert_eq!(report["total"]["requests_at_most"], json!(0));
    assert_eq!(report["confirmations_started"], json!(0));
    assert_eq!(report["within_declared"], json!(true));
    assert_eq!(report["copied_runs_not_added"], json!(0));
    assert_eq!(report["campaigns"][0]["digest"], json!(contract));
    assert_eq!(report["campaigns"][0]["declared_confirmations"], json!(20));
    assert_eq!(report["campaigns"][0]["recorded"], json!({}));
    Ok(())
}

#[test]
fn verify_refuses_bad_campaign_usage_arguments() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let campaign = root.join("usage-refusal-campaign");
    let Ok(contract) = shared_campaign(&campaign) else {
        panic!("failed to build the campaign-usage fixture");
    };
    let campaign_text = path_text(&campaign);

    let odd = invoke(&["verify", "campaign-usage", campaign_text.as_str()]);
    assert_eq!(odd.code, 2);
    assert_eq!(odd.stdout, "");
    assert!(
        odd.stderr.contains("give a digest after every folder"),
        "{}",
        odd.stderr
    );

    let mismatch = invoke(&[
        "verify",
        "campaign-usage",
        campaign_text.as_str(),
        "0".repeat(64).as_str(),
    ]);
    assert_eq!(mismatch.code, 2);
    assert_eq!(mismatch.stdout, "");
    assert!(
        mismatch.stderr.contains("digest mismatch"),
        "{}",
        mismatch.stderr
    );

    let ready = invoke(&[
        "verify",
        "campaign-usage",
        campaign_text.as_str(),
        contract.as_str(),
    ]);
    assert_eq!(ready.code, 0, "{}", ready.stderr);
}

#[test]
fn verify_forwards_label_sensitivity_refusal() -> TestResult<()> {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let campaign = root.join("sensitivity-campaign");
    let contract = shared_campaign(&campaign)?;
    let campaign_text = path_text(&campaign);
    let outcome = invoke(&[
        "verify",
        "label-sensitivity",
        campaign_text.as_str(),
        contract.as_str(),
    ]);
    assert_eq!(outcome.code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(
        outcome.stderr.starts_with("integrity failure:"),
        "{}",
        outcome.stderr
    );
    Ok(())
}

#[test]
fn verify_refuses_bad_label_sensitivity_arguments() {
    let odd = invoke(&["verify", "label-sensitivity", "campaign"]);
    assert_eq!(odd.code, 2);
    assert_eq!(odd.stdout, "");
    assert!(odd.stderr.contains("expected DIR DIGEST"), "{}", odd.stderr);

    let unknown = invoke(&[
        "verify",
        "label-sensitivity",
        "campaign",
        "digest",
        "--unknown",
    ]);
    assert_eq!(unknown.code, 2);
    assert_eq!(unknown.stdout, "");
    assert!(
        unknown.stderr.contains("unrecognized option: --unknown"),
        "{}",
        unknown.stderr
    );
}

#[test]
fn verify_forwards_group_regressions_refusal() -> TestResult<()> {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let campaign = root.join("sensitivity-campaign");
    let contract = shared_campaign(&campaign)?;
    let campaign_text = path_text(&campaign);
    let outcome = invoke(&[
        "verify",
        "group-regressions",
        campaign_text.as_str(),
        contract.as_str(),
    ]);
    assert_eq!(outcome.code, 2);
    assert_eq!(outcome.stdout, "");
    assert!(
        outcome.stderr.starts_with("integrity failure:"),
        "{}",
        outcome.stderr
    );
    Ok(())
}

#[test]
fn verify_refuses_bad_group_regressions_arguments() {
    let odd = invoke(&["verify", "group-regressions", "campaign"]);
    assert_eq!(odd.code, 2);
    assert_eq!(odd.stdout, "");
    assert!(odd.stderr.contains("expected DIR DIGEST"), "{}", odd.stderr);

    let unknown = invoke(&[
        "verify",
        "group-regressions",
        "campaign",
        "digest",
        "--unknown",
    ]);
    assert_eq!(unknown.code, 2);
    assert_eq!(unknown.stdout, "");
    assert!(
        unknown.stderr.contains("unrecognized option: --unknown"),
        "{}",
        unknown.stderr
    );
}
