//! Integration tests for deterministic bounded reflective optimization.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::{
    GatesError, JudgeRequest, JudgeResult, LLMJudge, RubricJudge, SkillMetric,
};
use hermes_evolve_lm::LmError;
use hermes_evolve_lm::budget::UsageSnapshot;
use hermes_evolve_lm::client::{LlmResponse, MockLlm};
use hermes_evolve_optimize::gepa_budget::GepaBudget;
use hermes_evolve_optimize::proposer::{ReflectionLm, SkillEditProposer};
use hermes_evolve_optimize::skill_module::SkillPredictor;
use hermes_evolve_pipeline::ReflectiveOptimizer;
use hermes_evolve_pipeline::mock::ScriptedPredictor;
use hermes_evolve_pipeline::optimizer::{OptimizeRequest, SkillOptimizer};
use hermes_evolve_pipeline::{OptimizerKind, PipelineError};

const BASELINE: &str = "Provide the baseline answer with enough detail to preserve its structure.";
const CHILD: &str = "Provide the improved answer with enough detail to preserve its structure.";
const MAX_BODY_CHARS: usize = 1_024;

struct TestContext {
    config: EvolutionConfig,
    metric: SkillMetric,
    train: Vec<EvalExample>,
    val: Vec<EvalExample>,
}

impl TestContext {
    fn new(train_count: usize, val_count: usize) -> Self {
        let train = (0..train_count)
            .map(|index| EvalExample::new(format!("train-{index}"), "exact:correct"))
            .collect();
        let val = (0..val_count)
            .map(|index| EvalExample::new(format!("val-{index}"), "exact:correct"))
            .collect();
        let iterations = GepaBudget::new(1, train_count, val_count)
            .unwrap()
            .min_iterations();
        Self {
            config: EvolutionConfig {
                iterations,
                ..EvolutionConfig::default()
            },
            metric: SkillMetric::exact(),
            train,
            val,
        }
    }

    fn request<'a>(
        &'a self,
        predictor: &'a dyn SkillPredictor,
        proposer: &'a mut SkillEditProposer,
        gepa_budget: &'a mut GepaBudget,
    ) -> OptimizeRequest<'a> {
        OptimizeRequest {
            optimizer: OptimizerKind::Gepa,
            iterations: self.config.iterations,
            baseline_body: BASELINE,
            frontmatter: "name: example\ndescription: example",
            proposer,
            config: &self.config,
            task_model: "task",
            reflection_model: "reflection",
            train: &self.train,
            val: &self.val,
            predictor,
            metric: &self.metric,
            seed: 19,
            gepa_budget: Some(gepa_budget),
        }
    }
}

fn default_proposer() -> SkillEditProposer {
    SkillEditProposer::new(BASELINE, MAX_BODY_CHARS, 1.0).unwrap()
}

fn response(body: &str) -> LlmResponse {
    LlmResponse::new(format!("<skill>{body}</skill>"), UsageSnapshot::default())
}

fn optimize_with(
    context: &TestContext,
    predictor: &dyn SkillPredictor,
    mock: &MockLlm,
) -> std::result::Result<String, PipelineError> {
    let mut proposer = default_proposer();
    let mut optimizer = ReflectiveOptimizer::new(ReflectionLm::new(mock, "reflection"));
    let mut budget = GepaBudget::new(
        context.config.iterations,
        context.train.len(),
        context.val.len(),
    )
    .unwrap();
    let mut request = context.request(predictor, &mut proposer, &mut budget);
    optimizer.optimize(&mut request)
}

fn improving_predictor(context: &TestContext) -> ScriptedPredictor {
    let mut predictor = ScriptedPredictor::new().with_fallback("wrong");
    for example in context.train.iter().chain(&context.val) {
        predictor = predictor.with_response(CHILD, &example.task_input, "correct");
    }
    predictor
}

struct BudgetPredictor;

impl SkillPredictor for BudgetPredictor {
    fn predict(&self, _skill_text: &str, _task_input: &str) -> Result<String, LmError> {
        Err(LmError::budget_exhausted("spent", "task"))
    }
}

struct MetricBudgetJudge;

impl RubricJudge for MetricBudgetJudge {
    fn evaluate(&self, _request: &JudgeRequest<'_>) -> Result<JudgeResult, GatesError> {
        let error = LmError::budget_exhausted("spent", "judge");
        Err(GatesError::BudgetExhausted(error.to_string()))
    }
}

fn assert_budget_exhausted(error: &PipelineError) {
    assert!(
        matches!(error, PipelineError::BudgetExhausted(_)),
        "{error}"
    );
}

#[test]
fn reflective_optimizer_returns_baseline_when_no_child_improves() {
    let context = TestContext::new(1, 1);
    let predictor = ScriptedPredictor::new().with_fallback("wrong");
    let mock = MockLlm::new(vec![response(CHILD)]);

    let body = optimize_with(&context, &predictor, &mock).unwrap();

    assert_eq!(body, BASELINE);
    assert_eq!(predictor.calls().len(), 7);
    assert!(
        !predictor
            .calls()
            .iter()
            .any(|(body, task)| body == CHILD && task == "val-0")
    );
    assert_eq!(mock.requests().len(), 1);
}

#[test]
fn reflective_optimizer_accepts_child_that_improves_minibatch_and_validation() {
    let context = TestContext::new(1, 1);
    let predictor = improving_predictor(&context);
    let mock = MockLlm::new(vec![response(CHILD)]);

    let body = optimize_with(&context, &predictor, &mock).unwrap();

    assert_eq!(body, CHILD);
    assert_eq!(predictor.calls().len(), 8);
    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    let prompt = &requests[0].messages[0].content;
    assert!(prompt.contains("\"Inputs\": \"train-0\""));
    assert!(prompt.contains("\"Generated Outputs\": \"wrong\""));
    assert!(prompt.contains("\"Feedback\":"));
    assert!(prompt.contains(&format!("at most {MAX_BODY_CHARS} characters long")));
}

#[test]
fn reflective_optimizer_measures_child_length_in_characters() {
    // Sixty two-byte characters fit a 100-character budget while exceeding
    // it in bytes, so a byte-length check would silently drop this child.
    let baseline = "Provide the baseline answer with enough detail to keep its structure intact.";
    let child = "é".repeat(60);
    let max_chars = 100;
    assert!(child.len() > max_chars);
    assert!(child.chars().count() <= max_chars);
    let context = TestContext::new(1, 1);
    let mut predictor = ScriptedPredictor::new().with_fallback("wrong");
    for example in context.train.iter().chain(&context.val) {
        predictor = predictor.with_response(child.as_str(), &example.task_input, "correct");
    }
    let mock = MockLlm::new(vec![response(&child)]);
    let mut proposer = SkillEditProposer::new(baseline, max_chars, 1.0).unwrap();
    let mut optimizer = ReflectiveOptimizer::new(ReflectionLm::new(&mock, "reflection"));
    let mut budget = GepaBudget::new(
        context.config.iterations,
        context.train.len(),
        context.val.len(),
    )
    .unwrap();
    let mut request = OptimizeRequest {
        baseline_body: baseline,
        ..context.request(&predictor, &mut proposer, &mut budget)
    };

    let body = optimizer.optimize(&mut request).unwrap();

    assert_eq!(body, child);
    assert_eq!(predictor.calls().len(), 8);
    assert_eq!(mock.requests().len(), 1);
}

#[test]
fn reflective_optimizer_skips_children_rejected_by_constraints() {
    let baseline = "Follow the procedure and run `check` before finishing.";
    let rejected = "Follow the procedure before finishing.";
    let context = TestContext::new(1, 1);
    let predictor = ScriptedPredictor::new().with_fallback("wrong");
    let mock = MockLlm::new(vec![response(rejected), response(rejected)]);
    let mut proposer = SkillEditProposer::new(baseline, MAX_BODY_CHARS, 1.0).unwrap();
    let mut optimizer = ReflectiveOptimizer::new(ReflectionLm::new(&mock, "reflection"));
    let mut budget = GepaBudget::new(
        context.config.iterations,
        context.train.len(),
        context.val.len(),
    )
    .unwrap();
    let mut request = OptimizeRequest {
        baseline_body: baseline,
        ..context.request(&predictor, &mut proposer, &mut budget)
    };

    let body = optimizer.optimize(&mut request).unwrap();

    assert_eq!(body, baseline);
    assert_eq!(predictor.calls().len(), 4);
    assert_eq!(mock.requests().len(), 2);
}

#[test]
fn reflective_optimizer_skips_perfect_minibatch() {
    let context = TestContext::new(1, 1);
    let predictor = ScriptedPredictor::new()
        .with_fallback("wrong")
        .with_response(BASELINE, "train-0", "correct");
    let mock = MockLlm::default();

    let body = optimize_with(&context, &predictor, &mock).unwrap();

    assert_eq!(body, BASELINE);
    assert_eq!(predictor.calls().len(), 4);
    assert_eq!(mock.requests().len(), 0);
}

#[test]
fn reflective_optimizer_stops_at_metric_call_budget() {
    let context = TestContext::new(3, 2);
    let predictor = improving_predictor(&context);
    let mock = MockLlm::new(vec![response(CHILD)]);

    let body = optimize_with(&context, &predictor, &mock).unwrap();

    assert_eq!(body, CHILD);
    assert!(predictor.calls().len() <= 10);
    assert_eq!(predictor.calls().len(), 10);
    assert_eq!(mock.requests().len(), 1);
}

fn deterministic_run() -> (String, Vec<(String, String)>, Vec<String>) {
    let context = TestContext::new(2, 1);
    let predictor = improving_predictor(&context);
    let mock = MockLlm::new(vec![response(CHILD)]);
    let body = optimize_with(&context, &predictor, &mock).unwrap();
    let prompts = mock
        .requests()
        .into_iter()
        .map(|request| request.messages[0].content.clone())
        .collect();
    (body, predictor.calls(), prompts)
}

#[test]
fn reflective_optimizer_is_deterministic_for_a_seed() {
    let first = deterministic_run();
    let second = deterministic_run();
    assert_eq!(first, second);
}

#[test]
fn reflective_optimizer_maps_lm_budget_exhaustion() {
    let context = TestContext::new(1, 1);
    let mock = MockLlm::default();
    let error = optimize_with(&context, &BudgetPredictor, &mock).unwrap_err();
    assert_budget_exhausted(&error);

    let context = TestContext::new(1, 1);
    let predictor = ScriptedPredictor::new().with_fallback("wrong");
    let mock = MockLlm::default();
    mock.push_error(LmError::budget_exhausted("spent", "reflection"));
    let error = optimize_with(&context, &predictor, &mock).unwrap_err();
    assert_budget_exhausted(&error);

    let mut context = TestContext::new(1, 1);
    context.metric =
        SkillMetric::default().with_judge(LLMJudge::new(context.config.clone(), MetricBudgetJudge));
    let predictor = ScriptedPredictor::new().with_fallback("wrong");
    let mock = MockLlm::default();
    let error = optimize_with(&context, &predictor, &mock).unwrap_err();
    assert_budget_exhausted(&error);
}

#[test]
fn reflective_optimizer_runs_mipro_whole_instruction_search() {
    let context = TestContext::new(1, 1);
    let predictor = improving_predictor(&context);
    let mock = MockLlm::new(vec![response(CHILD)]);
    let mut proposer = default_proposer();
    let mut optimizer = ReflectiveOptimizer::new(ReflectionLm::new(&mock, "reflection"));
    let mut budget = GepaBudget::new(
        context.config.iterations,
        context.train.len(),
        context.val.len(),
    )
    .unwrap();
    let mut request = OptimizeRequest {
        optimizer: OptimizerKind::Mipro,
        gepa_budget: None,
        ..context.request(&predictor, &mut proposer, &mut budget)
    };

    let body = optimizer.optimize(&mut request).unwrap();

    assert_eq!(body, CHILD);
    assert_eq!(predictor.calls().len(), 4);
    assert_eq!(mock.requests().len(), 1);
}
