//! Offline CLI contracts for `--record-holdout` and `holdout-replay`.
//!
//! The live run below scripts only local doubles; replay itself never builds a
//! model client and is invoked without any injected transport.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_cli::{Command, parse_args, run};
use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};
use hermes_evolve_pipeline::mock::{ScriptedPredictor, StaticDatasetProvider, StaticOptimizer};
use hermes_evolve_pipeline::options::{EvalSource, MetricKind, PipelineOptions};
use hermes_evolve_pipeline::pipeline::{PipelineDependencies, evolve};
use serde_json::Value;
use tempfile::TempDir;

const TIMESTAMP: &str = "20260101_000000_000000";
const RUBRIC: &str = "state final answer checklist ready";
const BASELINE_BODY: &str = "# Checklist\n\nFollow the checklist and report the final value.";
const EVOLVED_BODY: &str = "# Checklist\n\nFollow the checklist and state the final answer.";
const GOOD_OUTPUT: &str = "state final answer checklist ready";

type AnyResult<T> = std::result::Result<T, Box<dyn Error>>;

struct Run {
    root: TempDir,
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

fn rows() -> Vec<EvalExample> {
    (0..12)
        .map(|index| EvalExample::new(format!("heuristic {index}"), RUBRIC))
        .collect()
}

fn run_pipeline() -> AnyResult<Run> {
    let root = tempfile::tempdir()?;
    let skill = write_skill(root.path())?;
    let mut options = PipelineOptions::new(skill.to_string_lossy().into_owned());
    options.eval_source = EvalSource::Golden;
    options.metric = MetricKind::Heuristic;
    "fixture/reflection".clone_into(&mut options.optimizer_model);
    "fixture/task".clone_into(&mut options.eval_model);
    options.output_dir = Some(root.path().join("out"));
    options.hermes_repo = Some(root.path().to_path_buf());
    options.lesson_probes = false;
    options.record_holdout = true;
    options.config = EvolutionConfig {
        hermes_agent_path: Some(root.path().to_path_buf()),
        ..Default::default()
    };
    let rows = rows();
    let dataset = StaticDatasetProvider::new(DatasetSplit {
        train: rows[..2].to_vec(),
        val: rows[2..4].to_vec(),
        holdout: rows[4..].to_vec(),
    });
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let mut predictor = ScriptedPredictor::new().with_fallback("nothing relevant");
    for row in rows.into_iter().skip(4) {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input, GOOD_OUTPUT);
    }
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_timestamp(TIMESTAMP),
    )?;
    let run_dir = result.output_dir.ok_or("missing run directory")?;
    Ok(Run { root, run_dir })
}

fn invoke(args: &[&str]) -> (i32, String, String) {
    let owned: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    let cli = parse_args(&owned).expect("arguments parse");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run(&cli, &mut stdout, &mut stderr);
    (
        code,
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&stderr).into_owned(),
    )
}

#[test]
fn record_holdout_is_explicit_and_default_off() -> AnyResult<()> {
    let root = tempfile::tempdir()?;
    let skill = write_skill(root.path())?;
    let skill = skill.to_string_lossy().into_owned();
    let cli = parse_args(&["skill".to_owned(), "--skill".to_owned(), skill.clone()])?;
    let Command::Skill(args) = cli.command else {
        return Err("expected skill command".to_owned().into());
    };
    assert!(!args.pipeline_options().record_holdout);
    let cli = parse_args(&[
        "skill".to_owned(),
        "--skill".to_owned(),
        skill,
        "--record-holdout".to_owned(),
    ])?;
    let Command::Skill(args) = cli.command else {
        return Err("expected skill command".to_owned().into());
    };
    assert!(args.pipeline_options().record_holdout);
    Ok(())
}

#[test]
fn holdout_replay_prints_json_and_exits_zero() -> AnyResult<()> {
    let run = run_pipeline()?;
    let run_dir = run.run_dir.to_string_lossy().into_owned();
    let (code, stdout, stderr) = invoke(&["holdout-replay", &run_dir, "--json"]);
    assert_eq!(code, 0, "{stderr}");
    let report: Value = serde_json::from_str(&stdout)?;
    assert_eq!(report["replayed"], Value::Bool(true));
    assert_eq!(report["status"], Value::String("proxy_gain".to_owned()));
    assert_eq!(report["rows"], Value::from(16_u64));
    assert_eq!(report["units"], Value::from(8_u64));
    drop(run.root);
    Ok(())
}

#[test]
fn altered_metrics_exit_three_and_missing_evidence_exits_one() -> AnyResult<()> {
    let run = run_pipeline()?;
    let metrics_path = run.run_dir.join("metrics.json");
    let mut metrics: Value = serde_json::from_str(&fs::read_to_string(&metrics_path)?)?;
    metrics["evolved_scores"][0] = Value::from(0.5);
    fs::write(&metrics_path, serde_json::to_string_pretty(&metrics)?)?;
    let run_dir = run.run_dir.to_string_lossy().into_owned();
    let (code, _, stderr) = invoke(&["holdout-replay", &run_dir]);
    assert_eq!(code, 3, "{stderr}");
    assert!(stderr.contains("evolved_scores"), "{stderr}");

    let empty = tempfile::tempdir()?;
    let empty_path = empty.path().to_string_lossy().into_owned();
    let (code, _, stderr) = invoke(&["holdout-replay", &empty_path]);
    assert_eq!(code, 1, "{stderr}");
    assert!(stderr.contains("metrics.json"), "{stderr}");
    drop(run.root);
    Ok(())
}

#[test]
fn tampered_evidence_exits_one() -> AnyResult<()> {
    let run = run_pipeline()?;
    let evidence = run.run_dir.join("holdout_evidence.jsonl");
    let raw = fs::read_to_string(&evidence)?;
    let mut lines: Vec<String> = raw.split('\n').map(str::to_owned).collect();
    if let Some(row) = lines.get_mut(1) {
        *row = row.replacen("\"score\":", "\"score\":\"0.9\",\"ignored\":", 1);
    }
    fs::write(&evidence, lines.join("\n"))?;
    let run_dir = run.run_dir.to_string_lossy().into_owned();
    let (code, _, stderr) = invoke(&["holdout-replay", &run_dir]);
    assert_eq!(code, 1, "{stderr}");
    assert!(stderr.contains("digest mismatch"), "{stderr}");
    drop(run.root);
    Ok(())
}
