//! End-to-end logical evaluation budgets for the pure-Rust reflective search.

use std::cell::Cell;

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::{
    GatesError, JudgeRequest, JudgeResult, LLMJudge, RubricJudge, ScoreValue, SkillMetric,
};
use hermes_evolve_lm::LmError;
use hermes_evolve_lm::budget::UsageSnapshot;
use hermes_evolve_lm::client::{LlmResponse, MockLlm};
use hermes_evolve_optimize::gepa_budget::{GepaBudget, GepaBudgetReport};
use hermes_evolve_optimize::proposer::{ReflectionLm, SkillEditProposer};
use hermes_evolve_optimize::skill_module::SkillPredictor;
use hermes_evolve_pipeline::optimizer::{OptimizeRequest, SkillOptimizer};
use hermes_evolve_pipeline::{OptimizerKind, PipelineError, ReflectiveOptimizer};

const BASELINE: &str = "start";

#[derive(Debug)]
struct SearchRun {
    report: GepaBudgetReport,
    proposals: usize,
    outcome: Result<String, PipelineError>,
    physical_attempts: usize,
}

#[derive(Debug)]
struct RulesPredictor {
    attempts: Cell<usize>,
    fail_at: Option<usize>,
    attempts_per_slot: usize,
}

impl RulesPredictor {
    fn new(fail_at: Option<usize>, attempts_per_slot: usize) -> Self {
        Self {
            attempts: Cell::new(0),
            fail_at,
            attempts_per_slot,
        }
    }
}

impl SkillPredictor for RulesPredictor {
    fn predict(&self, skill_text: &str, task_input: &str) -> Result<String, LmError> {
        let mut last_attempt = 0_usize;
        for _ in 0..self.attempts_per_slot.max(1) {
            let attempt = self.attempts.get().saturating_add(1);
            self.attempts.set(attempt);
            last_attempt = attempt;
            if self.fail_at == Some(attempt) {
                return Err(LmError::Client("task failed".to_owned()));
            }
        }
        let _ = last_attempt;
        let number = task_input
            .rsplit_once('-')
            .and_then(|(_, suffix)| suffix.parse::<usize>().ok())
            .unwrap_or(0);
        Ok(if skill_text.contains(&format!("rule{}", number % 5)) {
            "yes".to_owned()
        } else {
            "no".to_owned()
        })
    }
}

#[derive(Debug)]
struct RaisedMetric {
    fail_at: usize,
    calls: std::sync::atomic::AtomicUsize,
}

impl RubricJudge for RaisedMetric {
    fn evaluate(&self, _request: &JudgeRequest<'_>) -> Result<JudgeResult, GatesError> {
        let calls = self
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            .saturating_add(1);
        if calls == self.fail_at {
            return Err(GatesError::Value("no score".to_owned()));
        }
        let score = ScoreValue::Number(0.0);
        Ok(JudgeResult {
            correctness: score.clone(),
            procedure_following: score.clone(),
            conciseness: score,
            feedback: Some("try again".to_owned()),
        })
    }
}

fn responses(count: usize) -> Vec<LlmResponse> {
    (0..count)
        .map(|index| {
            LlmResponse::new(
                format!("<skill>start rule{index}</skill>"),
                UsageSnapshot::default(),
            )
        })
        .collect()
}

fn examples(prefix: &str, numbers: std::ops::Range<usize>) -> Vec<EvalExample> {
    numbers
        .map(|number| EvalExample::new(format!("{prefix}-{number}"), "exact:yes"))
        .collect()
}

fn run_search(
    n_train: usize,
    n_val: usize,
    iterations: usize,
    limit: Option<usize>,
    metric_failure_at: Option<usize>,
    task_failure_at: Option<usize>,
    attempts_per_slot: usize,
    seed: u64,
) -> Result<SearchRun, Box<dyn std::error::Error>> {
    let config = EvolutionConfig {
        iterations,
        seed,
        ..EvolutionConfig::default()
    };
    let train = examples("train", 0..n_train);
    let val = examples("val", 100..100 + n_val);
    let predictor = RulesPredictor::new(task_failure_at, attempts_per_slot);
    let metric = metric_failure_at.map_or_else(SkillMetric::exact, |fail_at| {
        SkillMetric::default().with_judge(LLMJudge::new(
            config.clone(),
            RaisedMetric {
                fail_at,
                calls: std::sync::atomic::AtomicUsize::new(0),
            },
        ))
    });
    let mock = MockLlm::new(responses(128));
    let reflection = ReflectionLm::new(&mock, "reflection");
    let mut optimizer = ReflectiveOptimizer::new(reflection);
    let mut proposer = SkillEditProposer::new(BASELINE, 4_096, 0.0)?;
    let mut budget = GepaBudget::new(iterations, n_train, n_val)?;
    if let Some(limit) = limit {
        budget = budget.with_limit(limit);
    }
    let mut request = OptimizeRequest {
        optimizer: OptimizerKind::Gepa,
        iterations,
        baseline_body: BASELINE,
        frontmatter: "name: example\ndescription: example",
        proposer: &mut proposer,
        config: &config,
        task_model: "task",
        reflection_model: "reflection",
        train: &train,
        val: &val,
        predictor: &predictor,
        metric: &metric,
        seed,
        gepa_budget: Some(&mut budget),
    };
    let outcome = optimizer.optimize(&mut request);
    let proposals = mock.requests().len();
    let _ = request;
    Ok(SearchRun {
        report: budget.report(),
        proposals,
        outcome,
        physical_attempts: predictor.attempts.get(),
    })
}

fn ordinary_search(
    n_train: usize,
    n_val: usize,
    iterations: usize,
    limit: Option<usize>,
) -> Result<SearchRun, Box<dyn std::error::Error>> {
    run_search(n_train, n_val, iterations, limit, None, None, 1, 0)
}

#[test]
fn search_stays_inside_the_unchanged_limit() -> Result<(), Box<dyn std::error::Error>> {
    for (n_train, n_val) in [(10, 5), (5, 20), (16, 16), (2, 2), (8, 0)] {
        for iterations in [2, 3, 10] {
            let run = ordinary_search(n_train, n_val, iterations, None)?;
            let _body = run.outcome?;
            let report = run.report;
            assert_eq!(
                report.evaluation_limit,
                u64::try_from(iterations * (n_train + n_val))?
            );
            let charged = report.evaluations_charged.unwrap_or(0);
            assert!(charged <= report.evaluation_limit);
            assert_eq!(charged, report.metric_calls.scoring);
            let minimum = GepaBudget::new(iterations, n_train, n_val)?.minimum();
            if report.evaluation_limit >= u64::try_from(minimum)? {
                assert!(run.proposals > 0, "no proposal for {n_train}/{n_val}");
            }
        }
    }
    Ok(())
}

#[test]
fn minimum_is_exactly_enough_for_one_proposal() -> Result<(), Box<dyn std::error::Error>> {
    for (n_train, n_val) in [(10, 5), (5, 20), (2, 2), (8, 0)] {
        let minimum = GepaBudget::new(1, n_train, n_val)?.minimum();
        let enough = ordinary_search(n_train, n_val, 1, Some(minimum))?;
        let _body = enough.outcome?;
        assert_eq!(enough.proposals, 1);
        assert!(enough.report.evaluations_charged.unwrap_or(0) <= u64::try_from(minimum)?);

        let short = ordinary_search(n_train, n_val, 1, Some(minimum - 1))?;
        let _body = short.outcome?;
        assert_eq!(short.proposals, 0);
        let validation = if n_val == 0 { n_train } else { n_val };
        assert_eq!(
            short.report.evaluations_charged,
            Some(u64::try_from(validation)?)
        );
    }
    Ok(())
}

#[test]
fn failed_tasks_are_charged_but_never_scored() -> Result<(), Box<dyn std::error::Error>> {
    for threads in [1, 4] {
        let run = run_search(10, 5, 3, None, None, Some(9), 1, 0)?;
        assert!(run.outcome.is_err());
        let report = run.report;
        assert!(report.evaluations_charged.unwrap_or(0) <= report.evaluation_limit);
        assert!(report.metric_calls.scoring < report.evaluations_charged.unwrap_or(0));
        assert!(report.metric_calls.feedback > 0, "threads={threads}");
        assert_eq!(report.evaluations_charged, Some(9));
        assert_eq!(report.metric_calls.scoring, 8);
        assert_eq!(report.metric_calls.feedback, 3);
    }
    Ok(())
}

#[test]
fn raised_metric_calls_are_reported() -> Result<(), Box<dyn std::error::Error>> {
    let run = run_search(10, 5, 1, Some(16), Some(8), None, 1, 0)?;
    assert!(run.outcome.is_err());
    assert_eq!(run.proposals, 0);
    assert_eq!(run.report.evaluations_charged, Some(8));
    assert_eq!(run.report.metric_calls.scoring, 8);
    assert_eq!(run.report.metric_calls.feedback, 0);
    assert_eq!(run.report.metric_calls.raised, 1);
    Ok(())
}

#[test]
fn physical_retries_do_not_multiply_logical_charges() -> Result<(), Box<dyn std::error::Error>> {
    let run = run_search(1, 1, 4, None, None, None, 3, 0)?;
    let body = run.outcome?;
    assert!(body.contains("rule0"));
    assert_eq!(run.report.evaluations_charged, Some(8));
    assert_eq!(run.report.metric_calls.scoring, 8);
    assert_eq!(run.physical_attempts, 24);
    Ok(())
}

#[test]
fn missing_validation_uses_training_rows_for_baseline() -> Result<(), Box<dyn std::error::Error>> {
    let run = ordinary_search(8, 0, 1, Some(22))?;
    let _body = run.outcome?;
    assert!(run.report.evaluations_charged.unwrap_or(0) <= 22);
    assert_eq!(
        run.report.evaluations_charged,
        Some(run.report.metric_calls.scoring)
    );
    assert_eq!(run.proposals, 1);
    Ok(())
}

#[test]
fn an_injected_optimizer_is_not_required_for_mipro_accounting()
-> Result<(), Box<dyn std::error::Error>> {
    let predictor = RulesPredictor::new(None, 1);
    let config = EvolutionConfig::default();
    let train = examples("train", 0..1);
    let val = examples("val", 100..101);
    let metric = SkillMetric::exact();
    let mock = MockLlm::new(responses(1));
    let mut optimizer = ReflectiveOptimizer::new(ReflectionLm::new(&mock, "reflection"));
    let mut proposer = SkillEditProposer::new(BASELINE, 4_096, 0.0)?;
    let mut request = OptimizeRequest {
        optimizer: OptimizerKind::Mipro,
        iterations: 1,
        baseline_body: BASELINE,
        frontmatter: "name: example\ndescription: example",
        proposer: &mut proposer,
        config: &config,
        task_model: "task",
        reflection_model: "reflection",
        train: &train,
        val: &val,
        predictor: &predictor,
        metric: &metric,
        seed: 0,
        gepa_budget: None,
    };
    let _body = optimizer.optimize(&mut request)?;
    assert_eq!(predictor.attempts.get(), 4);
    Ok(())
}

fn evolve_failure(
    task_failure_at: Option<usize>,
    metric_failure_at: Option<usize>,
) -> Result<hermes_evolve_pipeline::EvolveResult, Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    std::fs::write(
        root.join("SKILL.md"),
        "---\nname: arithmetic\ndescription: docs\n---\n\nstart\n",
    )?;
    let expected = if metric_failure_at.is_some() {
        "yes"
    } else {
        "exact:yes"
    };
    let make_rows = |prefix: &str, numbers: std::ops::Range<usize>| {
        numbers
            .map(|number| EvalExample::new(format!("{prefix}-{number}"), expected))
            .collect::<Vec<_>>()
    };
    let provider = hermes_evolve_pipeline::mock::StaticDatasetProvider::new(
        hermes_evolve_dataset::types::DatasetSplit {
            train: make_rows("train", 0..10),
            val: make_rows("val", 100..105),
            holdout: make_rows("holdout", 200..208),
        },
    );
    let predictor = RulesPredictor::new(task_failure_at, 1);
    let mock = MockLlm::new(responses(1));
    let mut optimizer = ReflectiveOptimizer::new(ReflectionLm::new(&mock, "reflection"));
    let mut options = hermes_evolve_pipeline::PipelineOptions::new(
        root.join("SKILL.md").to_string_lossy().into_owned(),
    );
    options.optimizer = OptimizerKind::Gepa;
    options.iterations = 3;
    options.eval_source = hermes_evolve_pipeline::EvalSource::Golden;
    options.metric = if metric_failure_at.is_some() {
        hermes_evolve_pipeline::MetricKind::Judge
    } else {
        hermes_evolve_pipeline::MetricKind::Exact
    };
    "test/task".clone_into(&mut options.eval_model);
    "test/reflection".clone_into(&mut options.optimizer_model);
    options.output_dir = Some(root.join("out"));
    options.hermes_repo = Some(root.to_path_buf());
    options.lesson_probes = false;
    let mut dependencies =
        hermes_evolve_pipeline::PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_timestamp("20260101_000000_000000");
    if let Some(fail_at) = metric_failure_at {
        dependencies = dependencies.with_judge(std::sync::Arc::new(RaisedMetric {
            fail_at,
            calls: std::sync::atomic::AtomicUsize::new(0),
        }));
    }
    let result = hermes_evolve_pipeline::evolve(&options, dependencies)?;
    Ok(result)
}

#[test]
fn optimization_failures_preserve_the_budget_and_null_scores()
-> Result<(), Box<dyn std::error::Error>> {
    let task = evolve_failure(Some(9), None)?;
    assert_eq!(
        task.status,
        hermes_evolve_pipeline::RunStatus::EvaluationFailed
    );
    assert_eq!(
        task.metrics["failure_stage"],
        serde_json::json!("optimization")
    );
    let spent = &task.metrics["gepa_budget"];
    assert_eq!(spent["evaluation_limit"], serde_json::json!(45));
    assert_eq!(spent["evaluations_charged"], serde_json::json!(9));
    assert_eq!(spent["metric_calls"]["scoring"], serde_json::json!(8));
    assert_eq!(spent["metric_calls"]["feedback"], serde_json::json!(3));
    for key in ["baseline_score", "evolved_score", "improvement", "p_value"] {
        assert_eq!(task.metrics[key], serde_json::Value::Null);
    }

    let metric = evolve_failure(None, Some(8))?;
    assert_eq!(
        metric.status,
        hermes_evolve_pipeline::RunStatus::EvaluationFailed
    );
    let spent = &metric.metrics["gepa_budget"];
    assert_eq!(spent["evaluations_charged"], serde_json::json!(8));
    assert_eq!(spent["metric_calls"]["scoring"], serde_json::json!(8));
    assert_eq!(spent["metric_calls"]["raised"], serde_json::json!(1));
    for key in ["baseline_score", "evolved_score", "improvement", "p_value"] {
        assert_eq!(metric.metrics[key], serde_json::Value::Null);
    }
    Ok(())
}
