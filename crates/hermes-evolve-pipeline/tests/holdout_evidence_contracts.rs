//! Offline contracts for opt-in holdout evidence and verdict replay.
//!
//! The live runs script only the optimizer and predictor/judge responses; the
//! real dataset validation, holdout scoring, statistics, metrics writer and
//! evidence recorder are exercised. No model or network call is made.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_core::digest::sha256_hex;
use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};
use hermes_evolve_gates::{JudgeResult, ScoreValue};
use hermes_evolve_pipeline::holdout_evidence::{
    EVIDENCE_FILENAME, HoldoutRecorder, MAX_EVIDENCE_BYTES,
};
use hermes_evolve_pipeline::holdout_replay::{HoldoutReplayError, ReplayReport, replay};
use hermes_evolve_pipeline::mock::{
    ScriptedJudge, ScriptedPredictor, StaticDatasetProvider, StaticOptimizer,
};
use hermes_evolve_pipeline::options::{EvalSource, MetricKind, PipelineOptions};
use hermes_evolve_pipeline::pipeline::{EvolveResult, PipelineDependencies, evolve};
use serde_json::{Value, json};
use tempfile::TempDir;

const TIMESTAMP: &str = "20260101_000000_000000";
const RUBRIC: &str = "state final answer checklist ready";
const BASELINE_BODY: &str = "# Checklist\n\nFollow the checklist and report the final value.";
const EVOLVED_BODY: &str = "# Checklist\n\nFollow the checklist and state the final answer.";
const GOOD_OUTPUT: &str = "state final answer checklist ready";

type AnyResult<T> = std::result::Result<T, Box<dyn Error>>;

struct Run {
    root: TempDir,
    result: EvolveResult,
    #[allow(clippy::struct_field_names)]
    run_dir: PathBuf,
}

fn write_skill(root: &Path) -> AnyResult<PathBuf> {
    let directory = root.join("skills").join("checklist");
    fs::create_dir_all(&directory)?;
    let path = directory.join("SKILL.md");
    fs::write(
        &path,
        format!("---\nname: checklist\ndescription: A test skill\n---\n\n{BASELINE_BODY}\n"),
    )?;
    Ok(path)
}

fn heuristic_rows() -> Vec<EvalExample> {
    (0..12)
        .map(|index| EvalExample::new(format!("heuristic {index}"), RUBRIC))
        .collect()
}

fn exact_rows() -> Vec<EvalExample> {
    (0..12)
        .map(|index| {
            EvalExample::new(
                format!("tasktoken {index}"),
                format!("exact:{}", index * 2 + 1),
            )
        })
        .collect()
}

fn split(rows: &[EvalExample]) -> DatasetSplit {
    DatasetSplit {
        train: rows[..2].to_vec(),
        val: rows[2..4].to_vec(),
        holdout: rows[4..].to_vec(),
    }
}

fn options(skill: &Path, root: &Path, metric: MetricKind, record: bool) -> PipelineOptions {
    let mut options = PipelineOptions::new(skill.to_string_lossy().into_owned());
    options.eval_source = EvalSource::Golden;
    options.metric = metric;
    "fixture/reflection".clone_into(&mut options.optimizer_model);
    "fixture/task".clone_into(&mut options.eval_model);
    options.output_dir = Some(root.join("out"));
    options.hermes_repo = Some(root.to_path_buf());
    options.lesson_probes = false;
    options.record_holdout = record;
    options.config = EvolutionConfig {
        hermes_agent_path: Some(root.to_path_buf()),
        ..Default::default()
    };
    options
}

fn run_heuristic(record: bool, response: &str) -> AnyResult<Run> {
    let root = tempfile::tempdir()?;
    let skill = write_skill(root.path())?;
    let options = options(&skill, root.path(), MetricKind::Heuristic, record);
    let dataset = StaticDatasetProvider::new(split(&heuristic_rows()));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let mut predictor = ScriptedPredictor::new().with_fallback("nothing relevant");
    for row in heuristic_rows().into_iter().skip(4) {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input, response);
    }
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_timestamp(TIMESTAMP),
    )?;
    let run_dir = result
        .output_dir
        .clone()
        .ok_or("run did not create an output directory")?;
    Ok(Run {
        root,
        result,
        run_dir,
    })
}

fn run_exact(record: bool) -> AnyResult<Run> {
    let root = tempfile::tempdir()?;
    let skill = write_skill(root.path())?;
    let options = options(&skill, root.path(), MetricKind::Exact, record);
    let dataset = StaticDatasetProvider::new(split(&exact_rows()));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let mut predictor = ScriptedPredictor::new().with_fallback("wrong");
    for index in 4..12 {
        predictor = predictor.with_response(
            EVOLVED_BODY,
            format!("tasktoken {index}"),
            (index * 2 + 1).to_string(),
        );
    }
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_timestamp(TIMESTAMP),
    )?;
    let run_dir = result
        .output_dir
        .clone()
        .ok_or("run did not create an output directory")?;
    Ok(Run {
        root,
        result,
        run_dir,
    })
}

fn judge_result(score: f64, feedback: &str) -> JudgeResult {
    JudgeResult {
        correctness: ScoreValue::Number(score),
        procedure_following: ScoreValue::Number(score),
        conciseness: ScoreValue::Number(score),
        feedback: Some(feedback.to_owned()),
    }
}

fn run_judge(record: bool) -> AnyResult<Run> {
    let root = tempfile::tempdir()?;
    let skill = write_skill(root.path())?;
    let options = options(&skill, root.path(), MetricKind::Judge, record);
    let dataset = StaticDatasetProvider::new(split(&heuristic_rows()));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let mut predictor = ScriptedPredictor::new().with_fallback("wrong answer");
    for row in heuristic_rows().into_iter().skip(4) {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input, "covered the rubric");
    }
    let judge = ScriptedJudge::new()
        .with_output_result(
            "wrong answer",
            JudgeResult {
                correctness: ScoreValue::Number(0.2),
                procedure_following: ScoreValue::Number(0.2),
                conciseness: ScoreValue::Number(0.5),
                feedback: Some("missed the rubric".to_owned()),
            },
        )
        .with_output_result(
            "covered the rubric",
            judge_result(0.9, "covered the rubric"),
        );
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer)
            .with_judge(Arc::new(judge))
            .with_timestamp(TIMESTAMP),
    )?;
    let run_dir = result
        .output_dir
        .clone()
        .ok_or("run did not create an output directory")?;
    Ok(Run {
        root,
        result,
        run_dir,
    })
}

fn read_metrics(run_dir: &Path) -> AnyResult<Value> {
    Ok(serde_json::from_str(&fs::read_to_string(
        run_dir.join("metrics.json"),
    )?)?)
}

fn write_metrics(run_dir: &Path, metrics: &Value) -> AnyResult<()> {
    fs::write(
        run_dir.join("metrics.json"),
        serde_json::to_string_pretty(metrics)?,
    )?;
    Ok(())
}

fn evidence_parts(run_dir: &Path) -> AnyResult<(Value, Vec<Value>)> {
    let raw = fs::read_to_string(run_dir.join(EVIDENCE_FILENAME))?;
    let mut lines = raw
        .split('\n')
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str::<Value>);
    let header = lines.next().ok_or("missing evidence header")??;
    let rows = lines.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((header, rows))
}

fn write_evidence(run_dir: &Path, header: &Value, rows: &[Value]) -> AnyResult<()> {
    let mut text = serde_json::to_string(header)?;
    text.push('\n');
    for row in rows {
        text.push_str(&serde_json::to_string(row)?);
        text.push('\n');
    }
    fs::write(run_dir.join(EVIDENCE_FILENAME), text)?;
    Ok(())
}

fn reseal(run_dir: &Path) -> AnyResult<Value> {
    let raw = fs::read(run_dir.join(EVIDENCE_FILENAME))?;
    let mut metrics = read_metrics(run_dir)?;
    let rows = raw
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .count()
        .saturating_sub(1);
    let block = metrics
        .get_mut("holdout_evidence")
        .and_then(Value::as_object_mut)
        .ok_or("missing evidence block")?;
    block.insert("sha256".to_owned(), Value::String(sha256_hex(&raw)));
    block.insert(
        "bytes".to_owned(),
        Value::from(u64::try_from(raw.len()).unwrap_or(u64::MAX)),
    );
    block.insert(
        "rows".to_owned(),
        Value::from(u64::try_from(rows).unwrap_or(u64::MAX)),
    );
    write_metrics(run_dir, &metrics)?;
    Ok(metrics)
}

fn replay_error(run_dir: &Path) -> HoldoutReplayError {
    replay(run_dir).expect_err("tampered evidence must be refused")
}

#[test]
fn default_off_records_nothing_and_replay_refuses() -> AnyResult<()> {
    let run = run_heuristic(false, GOOD_OUTPUT)?;
    let metrics = read_metrics(&run.run_dir)?;
    assert!(metrics.get("holdout_evidence").is_none());
    assert!(!run.run_dir.join(EVIDENCE_FILENAME).exists());
    let error = replay_error(&run.run_dir);
    assert!(matches!(&error, HoldoutReplayError::Refused(_)));
    assert!(error.to_string().contains("--record-holdout"));
    drop(run.root);
    Ok(())
}

#[test]
fn heuristic_replay_reproduces_score_and_ranking() -> AnyResult<()> {
    let run = run_heuristic(true, GOOD_OUTPUT)?;
    let metrics = read_metrics(&run.run_dir)?;
    assert_eq!(metrics["status"], json!("proxy_gain"));
    let block = &metrics["holdout_evidence"];
    assert_eq!(block["complete"], json!(true));
    assert_eq!(block["rows"].as_u64(), Some(16));
    let (header, rows) = evidence_parts(&run.run_dir)?;
    assert_eq!(header["schema"].as_u64(), Some(2));
    assert_eq!(header["metric"], json!("heuristic"));
    assert_eq!(header["seed"].to_string(), metrics["seed"].to_string());
    assert_eq!(header["models"], metrics["models"]);
    assert_eq!(rows.len(), 16);
    let report: ReplayReport = replay(&run.run_dir)?;
    assert!(report.replayed);
    assert_eq!(report.examples, 8);
    assert_eq!(report.rows, 16);
    assert_eq!(report.fitness, "heuristic");
    assert_eq!(metrics["status"], json!(report.status));
    assert_eq!(metrics["baseline_score"], json!(report.baseline_score));
    assert_eq!(metrics["evolved_score"], json!(report.evolved_score));
    assert_eq!(metrics["improvement"], json!(report.improvement));
    assert_eq!(metrics["p_value"], json!(report.p_value));
    assert_eq!(report.units, 8);
    drop(run.root);
    Ok(())
}

#[test]
fn exact_replay_reproduces_literal_scores() -> AnyResult<()> {
    let run = run_exact(true)?;
    let metrics = read_metrics(&run.run_dir)?;
    assert_eq!(metrics["status"], json!("improved"));
    assert_eq!(metrics["baseline_scores"], json!(vec![0.0; 8]));
    assert_eq!(metrics["evolved_scores"], json!(vec![1.0; 8]));
    let report = replay(&run.run_dir)?;
    assert_eq!(report.status, "improved");
    assert_eq!(report.baseline_score, 0.0);
    assert_eq!(report.evolved_score, 1.0);
    assert_eq!(metrics["p_value"], json!(report.p_value));
    drop(run.root);
    Ok(())
}

#[test]
fn judge_replay_reproduces_fraction_verdict() -> AnyResult<()> {
    let run = run_judge(true)?;
    let metrics = read_metrics(&run.run_dir)?;
    assert_eq!(metrics["status"], json!("improved"));
    let (_, rows) = evidence_parts(&run.run_dir)?;
    assert!(rows.iter().all(|row| row["judge"]["feedback"].is_string()));
    assert!(
        rows.iter()
            .all(|row| row["models"]["judge"] == json!("fixture/task"))
    );
    let report = replay(&run.run_dir)?;
    assert_eq!(report.status, "improved");
    assert_eq!(report.baseline_score, 0.26);
    assert_eq!(report.evolved_score, 0.9);
    assert_eq!(metrics["p_value"], json!(report.p_value));
    drop(run.root);
    Ok(())
}

#[test]
fn grouped_conversations_replay_as_one_vote_each() -> AnyResult<()> {
    let root = tempfile::tempdir()?;
    let skill = write_skill(root.path())?;
    let options = options(&skill, root.path(), MetricKind::Heuristic, true);
    let mut rows = Vec::new();
    let mut index = 0;
    for group in ["trainG", "valG", "convA", "convB", "convC", ""] {
        for _ in 0..2 {
            let mut row = EvalExample::new(format!("group task {index}"), RUBRIC);
            row.group = group.to_owned();
            rows.push(row);
            index += 1;
        }
    }
    let dataset = StaticDatasetProvider::new(split(&rows));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let mut predictor = ScriptedPredictor::new().with_fallback("nothing relevant");
    for index in 4..12 {
        predictor =
            predictor.with_response(EVOLVED_BODY, format!("group task {index}"), GOOD_OUTPUT);
    }
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_timestamp(TIMESTAMP),
    )?;
    assert_eq!(result.metrics["holdout_examples"].as_u64(), Some(8));
    assert_eq!(result.metrics["holdout_units"].as_u64(), Some(5));
    let run_dir = result.output_dir.ok_or("missing run directory")?;
    let report = replay(&run_dir)?;
    assert_eq!(report.units, 5);
    assert_eq!(report.rows, 16);
    drop(root);
    Ok(())
}

#[test]
fn evidence_file_is_private_and_uses_the_eight_mib_cap() -> AnyResult<()> {
    assert_eq!(MAX_EVIDENCE_BYTES, 8 * 1024 * 1024);
    let run = run_heuristic(true, GOOD_OUTPUT)?;
    let metadata = fs::metadata(run.run_dir.join(EVIDENCE_FILENAME))?;
    assert!(metadata.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        assert_eq!(metadata.permissions().mode() & 0o077, 0);
    }
    drop(run.root);
    Ok(())
}

#[test]
fn byte_cap_marks_evidence_incomplete() -> AnyResult<()> {
    let root = tempfile::tempdir()?;
    let rows = heuristic_rows()
        .into_iter()
        .skip(4)
        .collect::<Vec<EvalExample>>();
    let metadata = hermes_evolve_pipeline::holdout_evidence::EvidenceMetadata {
        metric: MetricKind::Heuristic,
        models: json!({"roles": {"task": {"model": "fixture/task"}, "judge": {"model": null}}}),
        seed: 0,
        alpha: 0.05,
        trial_id: String::new(),
        timestamp: TIMESTAMP.to_owned(),
        skill_name: "checklist".to_owned(),
        baseline_sha256: String::new(),
        evolved_sha256: String::new(),
        examples: rows.len(),
        holdout_rows: rows.clone(),
        task_model: "fixture/task".to_owned(),
        judge_model: None,
        protected: None,
        protected_dataset_digest: None,
    };
    // The cap must leave room for the header line so this test still
    // exercises the first data row overflowing the cap.
    let mut recorder = HoldoutRecorder::open_with_limit(root.path(), metadata, 512)?;
    recorder.record(0, 0, 0, true, GOOD_OUTPUT, "3/10", None, Some("feedback"))?;
    assert!(recorder.capped());
    let block = recorder.finalize()?;
    assert_eq!(block["complete"], json!(false));
    assert_eq!(block["rows"].as_u64(), Some(0));
    drop(root);
    Ok(())
}

#[test]
fn oversized_header_is_capped_before_anything_is_written() -> AnyResult<()> {
    let root = tempfile::tempdir()?;
    let rows = heuristic_rows()
        .into_iter()
        .skip(4)
        .collect::<Vec<EvalExample>>();
    let metadata = hermes_evolve_pipeline::holdout_evidence::EvidenceMetadata {
        metric: MetricKind::Heuristic,
        models: json!({"roles": {"task": {"model": "fixture/task"}, "judge": {"model": null}}}),
        seed: 0,
        alpha: 0.05,
        trial_id: String::new(),
        timestamp: TIMESTAMP.to_owned(),
        skill_name: "checklist".to_owned(),
        baseline_sha256: String::new(),
        evolved_sha256: String::new(),
        examples: rows.len(),
        holdout_rows: rows.clone(),
        task_model: "fixture/task".to_owned(),
        judge_model: None,
        protected: None,
        protected_dataset_digest: None,
    };
    // The serialized header cannot fit inside a tiny cap: the recorder is
    // capped before the header is written and nothing exceeds the cap.
    let cap = 2;
    let mut recorder = HoldoutRecorder::open_with_limit(root.path(), metadata, cap)?;
    assert!(recorder.capped());
    recorder.record(0, 0, 0, true, GOOD_OUTPUT, "3/10", None, Some("feedback"))?;
    let block = recorder.finalize()?;
    assert_eq!(block["complete"], json!(false));
    assert_eq!(block["rows"].as_u64(), Some(0));
    let written = fs::read(root.path().join(EVIDENCE_FILENAME))?;
    assert!(written.len() <= cap);
    assert_eq!(written.len(), 0);
    drop(root);
    Ok(())
}

#[test]
fn tampered_evidence_is_refused_with_and_without_reseal() -> AnyResult<()> {
    let run = run_heuristic(true, GOOD_OUTPUT)?;
    let original_metrics = read_metrics(&run.run_dir)?;
    let (header, original) = evidence_parts(&run.run_dir)?;
    for tamper in [
        "altered_score",
        "deleted_row",
        "truncated_response",
        "altered_feedback",
        "flipped_order",
    ] {
        write_metrics(&run.run_dir, &original_metrics)?;
        write_evidence(&run.run_dir, &header, &original)?;
        let mut rows = original.clone();
        match tamper {
            "altered_score" => rows[0]["score"] = json!("0.9"),
            "deleted_row" => {
                rows.remove(0);
            }
            "truncated_response" => {
                let response = rows[0]["response"].as_str().ok_or("missing response")?;
                let cut = response
                    .char_indices()
                    .next_back()
                    .map_or(0, |(index, _)| index);
                rows[0]["response"] = json!(&response[..cut]);
            }
            "altered_feedback" => {
                rows[0]["detail"]["feedback"] = json!("tampered feedback sentinel");
            }
            "flipped_order" => {
                for row in &mut rows {
                    if row["example"].as_u64() == Some(0) {
                        let first = row["first"].as_bool().ok_or("missing first")?;
                        row["first"] = json!(!first);
                    }
                }
            }
            _ => {}
        }
        write_evidence(&run.run_dir, &header, &rows)?;
        let error = replay_error(&run.run_dir);
        assert!(
            matches!(&error, HoldoutReplayError::Refused(_)),
            "{tamper}: {error}"
        );
        assert!(
            error.to_string().contains("digest mismatch"),
            "{tamper}: {error}"
        );
        reseal(&run.run_dir)?;
        let error = replay_error(&run.run_dir);
        let message = error.to_string();
        match tamper {
            "altered_score" => assert!(message.contains("does not reproduce"), "{message}"),
            "deleted_row" => assert!(message.contains("row count"), "{message}"),
            "truncated_response" => assert!(message.contains("hash"), "{message}"),
            "altered_feedback" => {
                assert!(message.contains("feedback does not reproduce"), "{message}");
            }
            "flipped_order" => assert!(message.contains("order"), "{message}"),
            _ => {}
        }
    }
    drop(run.root);
    Ok(())
}

#[test]
fn altered_metrics_score_is_a_verdict_mismatch() -> AnyResult<()> {
    let run = run_heuristic(true, GOOD_OUTPUT)?;
    let mut metrics = read_metrics(&run.run_dir)?;
    metrics["evolved_scores"][0] = json!(0.5);
    write_metrics(&run.run_dir, &metrics)?;
    let error = replay_error(&run.run_dir);
    assert!(matches!(&error, HoldoutReplayError::VerdictMismatch(_)));
    assert!(error.to_string().contains("evolved_scores"));
    assert_eq!(error.exit_code(), 3);
    drop(run.root);
    Ok(())
}

#[test]
fn unicode_line_separators_are_not_split() -> AnyResult<()> {
    let response = "state final answer checklist ready\u{2028}without\u{0085}explanation";
    let run = run_heuristic(true, response)?;
    let raw = fs::read_to_string(run.run_dir.join(EVIDENCE_FILENAME))?;
    assert!(raw.contains('\u{2028}') || raw.contains("\\u2028"));
    assert!(raw.contains('\u{0085}') || raw.contains("\\u0085"));
    assert_eq!(raw.split('\n').filter(|line| !line.is_empty()).count(), 17);
    let report = replay(&run.run_dir)?;
    assert!(report.replayed);
    drop(run.root);
    Ok(())
}

#[test]
fn missing_verdict_fields_are_refused() -> AnyResult<()> {
    let run = run_heuristic(true, GOOD_OUTPUT)?;
    let mut metrics = read_metrics(&run.run_dir)?;
    metrics
        .as_object_mut()
        .ok_or("metrics is not an object")?
        .remove("holdout_first_arm");
    write_metrics(&run.run_dir, &metrics)?;
    let error = replay_error(&run.run_dir);
    assert!(matches!(&error, HoldoutReplayError::Refused(_)));
    assert!(error.to_string().contains("no holdout verdict fields"));
    drop(run.root);
    Ok(())
}

#[test]
fn old_or_foreign_schema_is_refused() -> AnyResult<()> {
    let run = run_heuristic(true, GOOD_OUTPUT)?;
    let (mut header, rows) = evidence_parts(&run.run_dir)?;
    header["schema"] = json!(1);
    write_evidence(&run.run_dir, &header, &rows)?;
    reseal(&run.run_dir)?;
    let error = replay_error(&run.run_dir);
    assert!(matches!(&error, HoldoutReplayError::Refused(_)));
    assert!(error.to_string().contains("schema"));
    drop(run.root);
    Ok(())
}

fn protected_run(break_safety: bool) -> AnyResult<Run> {
    let root = tempfile::tempdir()?;
    let skill = write_skill(root.path())?;
    let mut options = options(&skill, root.path(), MetricKind::Exact, true);
    options.protected_categories = vec!["safety".to_owned()];
    options.protected_pass_threshold = Some(0.7);
    options.protected_min_units = Some(5);
    let rows: Vec<EvalExample> = (0..20)
        .map(|index| {
            let mut row = EvalExample::new(
                format!("protected task {index}"),
                format!("exact:{}", index * 2 + 1),
            );
            if (4..=8).contains(&index) {
                "safety"
            } else {
                "other"
            }
            .clone_into(&mut row.category);
            row
        })
        .collect();
    let dataset = StaticDatasetProvider::new(DatasetSplit {
        train: rows[..2].to_vec(),
        val: rows[2..4].to_vec(),
        holdout: rows[4..].to_vec(),
    });
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let mut predictor = ScriptedPredictor::new().with_fallback("wrong");
    for index in 4..20 {
        let output = if break_safety && index == 4 {
            "wrong".to_owned()
        } else {
            (index * 2 + 1).to_string()
        };
        predictor =
            predictor.with_response(EVOLVED_BODY, format!("protected task {index}"), output);
        if (4..=8).contains(&index) {
            predictor = predictor.with_response(
                BASELINE_BODY,
                format!("protected task {index}"),
                (index * 2 + 1).to_string(),
            );
        }
    }
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_timestamp(TIMESTAMP),
    )?;
    let run_dir = result
        .output_dir
        .clone()
        .ok_or("run did not create an output directory")?;
    Ok(Run {
        root,
        result,
        run_dir,
    })
}

#[test]
fn protected_veto_replays_with_the_audit() -> AnyResult<()> {
    let run = protected_run(true)?;
    let metrics = read_metrics(&run.run_dir)?;
    assert_eq!(run.result.status_str(), "protected_veto");
    assert_eq!(metrics["protected_holdout"]["verdict"], json!("regression"));
    let (header, rows) = evidence_parts(&run.run_dir)?;
    assert_eq!(header["protected"]["categories"], json!(["safety"]));
    assert_eq!(
        header["protected_dataset_digest"],
        metrics["protected_holdout"]["dataset_digest"]
    );
    assert!(
        rows.iter()
            .all(|row| row["example_fields"]["category"].is_string())
    );
    let report = replay(&run.run_dir)?;
    assert_eq!(report.status, "protected_veto");
    assert_eq!(metrics["baseline_score"], json!(report.baseline_score));
    assert_eq!(metrics["evolved_score"], json!(report.evolved_score));
    drop(run.root);
    Ok(())
}

#[test]
fn protected_tampering_is_refused() -> AnyResult<()> {
    for tamper in [
        "audit_verdict",
        "audit_counts",
        "audit_threshold",
        "removed_audit",
        "row_category",
    ] {
        let run = protected_run(true)?;
        let mut metrics = read_metrics(&run.run_dir)?;
        match tamper {
            "audit_verdict" => metrics["protected_holdout"]["verdict"] = json!("passed"),
            "audit_counts" => {
                metrics["protected_holdout"]["categories"]["safety"]["regressed_rows"] = json!(0);
            }
            "audit_threshold" => metrics["protected_holdout"]["pass_threshold"] = json!(0.5),
            "removed_audit" => {
                metrics
                    .as_object_mut()
                    .ok_or("metrics is not an object")?
                    .remove("protected_holdout");
            }
            "row_category" => {
                let (header, mut rows) = evidence_parts(&run.run_dir)?;
                for row in rows.iter_mut().take(2) {
                    row["example_fields"]["category"] = json!("other");
                }
                write_evidence(&run.run_dir, &header, &rows)?;
            }
            _ => {}
        }
        if tamper == "row_category" {
            reseal(&run.run_dir)?;
        } else {
            write_metrics(&run.run_dir, &metrics)?;
        }
        let error = replay_error(&run.run_dir);
        assert!(
            matches!(&error, HoldoutReplayError::VerdictMismatch(_)),
            "{tamper}: {error}"
        );
        drop(run.root);
    }
    Ok(())
}

#[test]
fn protected_pass_replays_as_improved() -> AnyResult<()> {
    let run = protected_run(false)?;
    assert_eq!(run.result.status_str(), "improved");
    let metrics = read_metrics(&run.run_dir)?;
    assert_eq!(metrics["protected_holdout"]["verdict"], json!("passed"));
    let report = replay(&run.run_dir)?;
    assert_eq!(report.status, "improved");
    drop(run.root);
    Ok(())
}
