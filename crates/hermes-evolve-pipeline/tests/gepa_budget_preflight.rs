//! Pipeline preflight for the declared GEPA logical evaluation allowance.

use std::path::Path;

use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};
use hermes_evolve_pipeline::mock::{
    OptimizeSummary, ScriptedPredictor, StaticDatasetProvider, StaticOptimizer,
};
use hermes_evolve_pipeline::{
    EvalSource, MetricKind, OptimizerKind, PipelineDependencies, PipelineOptions, RunStatus, evolve,
};

const TIMESTAMP: &str = "20260101_000000_000000";
const SKILL: &str =
    "---\nname: manual\ndescription: docs\n---\n\nFollow the instructions carefully.\n";

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
type TestResult = AnyResult<()>;

fn dataset() -> StaticDatasetProvider {
    let rows = (0..12)
        .map(|index| EvalExample::new(format!("case {index}"), "exact:ok"))
        .collect::<Vec<_>>();
    let (train, remaining) = rows.split_at(4);
    let (val, holdout) = remaining.split_at(4);
    StaticDatasetProvider::new(DatasetSplit {
        train: train.to_vec(),
        val: val.to_vec(),
        holdout: holdout.to_vec(),
    })
}

fn options(root: &Path, optimizer: OptimizerKind, iterations: usize) -> PipelineOptions {
    let skill_path = root.join("SKILL.md");
    let mut options = PipelineOptions::new(skill_path.to_string_lossy().into_owned());
    options.optimizer = optimizer;
    options.iterations = iterations;
    options.eval_source = EvalSource::Golden;
    options.metric = MetricKind::Exact;
    "test/task".clone_into(&mut options.eval_model);
    "test/reflection".clone_into(&mut options.optimizer_model);
    options.output_dir = Some(root.join("out"));
    options.hermes_repo = Some(root.to_path_buf());
    options.lesson_probes = false;
    options
}

#[test]
fn cli_refuses_a_limit_without_room_for_one_edit() -> TestResult {
    for (optimizer_kind, iterations, refused) in [
        (OptimizerKind::Gepa, 1, true),
        (OptimizerKind::Gepa, 2, false),
        (OptimizerKind::Mipro, 1, false),
    ] {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        std::fs::write(root.join("SKILL.md"), SKILL)?;
        let options = options(root, optimizer_kind, iterations);
        let predictor = ScriptedPredictor::new().with_fallback("no");
        let provider = dataset();
        let mut optimizer = StaticOptimizer::failing("reached optimizer setup");
        let result = evolve(
            &options,
            PipelineDependencies::new(&predictor, &provider, &mut optimizer)
                .with_timestamp(TIMESTAMP),
        );
        if refused {
            let error = result.err().ok_or("insufficient allowance was accepted")?;
            let text = error.to_string();
            assert!(
                text.contains("allows 8 logical GEPA slots, but GEPA needs 14"),
                "{text}"
            );
            assert!(text.contains("Use --iterations 2 or more"), "{text}");
            assert!(!root.join("out").exists());
            assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
            assert_eq!(predictor.calls().len(), 0);
        } else {
            let result = result?;
            assert_eq!(result.status, RunStatus::EvaluationFailed);
            assert_eq!(optimizer.requests().len(), 1);
            assert!(root.join("out").exists());
            if optimizer_kind == OptimizerKind::Gepa {
                let spent = result.metrics.get("gepa_budget").ok_or("missing ledger")?;
                assert_eq!(
                    spent
                        .get("evaluation_limit")
                        .and_then(serde_json::Value::as_u64),
                    Some(16)
                );
            } else {
                assert!(result.metrics.get("gepa_budget").is_none());
            }
        }
    }
    Ok(())
}

#[test]
fn unreconciled_task_starts_fail_before_any_holdout_verdict() -> TestResult {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    std::fs::write(root.join("SKILL.md"), SKILL)?;
    let mut run_options = options(root, OptimizerKind::Gepa, 2);
    run_options.cap_task_starts = true;
    let predictor = ScriptedPredictor::new().with_fallback("no");
    let provider = dataset();
    let mut optimizer = StaticOptimizer::unchanged();

    let result = evolve(
        &run_options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )?;

    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.metrics["failure_stage"], "optimization");
    assert_eq!(
        result.metrics["message"],
        "Task starts do not match the GEPA cases charged. No holdout verdict."
    );
    assert_eq!(result.metrics["gepa_budget"]["task_starts"], 0);
    assert_eq!(result.metrics["gepa_budget"]["task_starts_refused"], 0);
    for key in ["baseline_score", "evolved_score", "improvement", "p_value"] {
        assert!(result.metrics[key].is_null(), "{key}");
    }
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
    Ok(())
}
