//! Deterministic test doubles for the pipeline injection traits.

use std::collections::BTreeMap;
use std::sync::Mutex;

use hermes_evolve_dataset::types::DatasetSplit;
use hermes_evolve_gates::{
    ConstraintResult, ConstraintValidator, GatesError, JudgeRequest, JudgeResult, RubricJudge,
    ScoreValue,
};
use hermes_evolve_lm::LmError;
use hermes_evolve_optimize::skill_module::SkillPredictor;

use crate::dataset::{DatasetProvider, DatasetRequest, SyntheticGenerator};
use crate::optimizer::{OptimizeRequest, SkillOptimizer};
use crate::options::OptimizerKind;
use crate::pipeline::CandidateTestGate;
use crate::{PipelineError, Result};

/// Build a judge result with identical dimensions and one feedback string.
pub fn judge_result(score: f64, feedback: impl Into<String>) -> JudgeResult {
    let value = ScoreValue::Number(score);
    JudgeResult {
        correctness: value.clone(),
        procedure_following: value.clone(),
        conciseness: value,
        feedback: Some(feedback.into()),
    }
}

/// Deterministic predictor keyed by exact skill text and task input.
#[derive(Debug, Default)]
pub struct ScriptedPredictor {
    responses: BTreeMap<(String, String), String>,
    fallback: Option<String>,
    calls: Mutex<Vec<(String, String)>>,
}

impl ScriptedPredictor {
    /// Create a predictor with no scripted responses.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an exact `(skill_text, task_input)` response.
    pub fn with_response(
        mut self,
        skill_text: impl Into<String>,
        task_input: impl Into<String>,
        output: impl Into<String>,
    ) -> Self {
        self.responses
            .insert((skill_text.into(), task_input.into()), output.into());
        self
    }

    /// Set a fallback response returned when no exact response matches.
    pub fn with_fallback(mut self, output: impl Into<String>) -> Self {
        self.fallback = Some(output.into());
        self
    }

    /// Replace the fallback response.
    pub fn set_fallback(&mut self, output: impl Into<String>) {
        self.fallback = Some(output.into());
    }

    /// Return a copy of all `(skill_text, task_input)` calls in order.
    pub fn calls(&self) -> Vec<(String, String)> {
        lock_records(&self.calls).clone()
    }

    /// Remove and return all recorded calls in order.
    pub fn take_calls(&self) -> Vec<(String, String)> {
        std::mem::take(&mut *lock_records(&self.calls))
    }
}

impl SkillPredictor for ScriptedPredictor {
    fn predict(&self, skill_text: &str, task_input: &str) -> std::result::Result<String, LmError> {
        lock_records(&self.calls).push((skill_text.to_owned(), task_input.to_owned()));
        let key = (skill_text.to_owned(), task_input.to_owned());
        if let Some(output) = self.responses.get(&key) {
            return Ok(output.clone());
        }
        if let Some(output) = &self.fallback {
            return Ok(output.clone());
        }
        Err(LmError::MockExhausted)
    }
}

/// Summary of one optimizer request recorded by [`StaticOptimizer`].
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeSummary {
    /// Optimizer family requested.
    pub optimizer: OptimizerKind,
    /// Iteration budget requested.
    pub iterations: usize,
    /// Baseline body supplied to the optimizer.
    pub baseline_body: String,
    /// Baseline frontmatter supplied to the optimizer.
    pub frontmatter: String,
    /// Character budget configured on the proposer.
    pub max_body_chars: usize,
    /// Minimum code-span retention configured on the proposer.
    pub min_retention: f64,
    /// Task model identifier.
    pub task_model: String,
    /// Reflection model identifier.
    pub reflection_model: String,
}

/// Optimizer double that returns a scripted body, keeps the baseline, or fails.
#[derive(Debug)]
pub struct StaticOptimizer {
    outcome: StaticOutcome,
    requests: Vec<OptimizeSummary>,
}

#[derive(Debug)]
enum StaticOutcome {
    Body(String),
    Unchanged,
    Failure(String),
    Budget(String),
}

impl StaticOptimizer {
    /// Return a fixed candidate body.
    pub fn new(body: impl Into<String>) -> Self {
        Self {
            outcome: StaticOutcome::Body(body.into()),
            requests: Vec::new(),
        }
    }

    /// Return the baseline body unchanged.
    pub fn unchanged() -> Self {
        Self {
            outcome: StaticOutcome::Unchanged,
            requests: Vec::new(),
        }
    }

    /// Fail with an optimizer error.
    pub fn failing(message: impl Into<String>) -> Self {
        Self {
            outcome: StaticOutcome::Failure(message.into()),
            requests: Vec::new(),
        }
    }

    /// Fail with a shared-budget exhaustion error.
    pub fn budget_exhausted(reason: impl Into<String>) -> Self {
        Self {
            outcome: StaticOutcome::Budget(reason.into()),
            requests: Vec::new(),
        }
    }

    /// Return the summaries recorded for each optimizer call.
    pub fn requests(&self) -> &[OptimizeSummary] {
        &self.requests
    }
}

impl SkillOptimizer for StaticOptimizer {
    fn optimize(&mut self, request: &mut OptimizeRequest<'_>) -> Result<String> {
        self.requests.push(OptimizeSummary {
            optimizer: request.optimizer,
            iterations: request.iterations,
            baseline_body: request.baseline_body.to_owned(),
            frontmatter: request.frontmatter.to_owned(),
            max_body_chars: request.proposer.max_chars(),
            min_retention: request.proposer.min_retention(),
            task_model: request.task_model.to_owned(),
            reflection_model: request.reflection_model.to_owned(),
        });
        match &self.outcome {
            StaticOutcome::Body(body) => Ok(body.clone()),
            StaticOutcome::Unchanged => Ok(request.baseline_body.to_owned()),
            StaticOutcome::Failure(message) => Err(PipelineError::Optimizer(message.clone())),
            StaticOutcome::Budget(reason) => Err(PipelineError::BudgetExhausted(reason.clone())),
        }
    }
}

/// Dataset provider returning one fixed split container.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticDatasetProvider {
    dataset: DatasetSplit,
}

impl StaticDatasetProvider {
    /// Wrap a pre-built dataset.
    pub fn new(dataset: DatasetSplit) -> Self {
        Self { dataset }
    }

    /// Return the wrapped dataset.
    pub fn dataset(&self) -> &DatasetSplit {
        &self.dataset
    }
}

impl DatasetProvider for StaticDatasetProvider {
    fn load(&self, _request: &DatasetRequest<'_>) -> Result<DatasetSplit> {
        Ok(self.dataset.clone())
    }
}

/// Synthetic generator returning one fixed raw output string.
#[derive(Debug, Clone)]
pub struct StaticSyntheticGenerator {
    output: String,
}

impl StaticSyntheticGenerator {
    /// Wrap a fixed generator output.
    pub fn new(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
        }
    }
}

impl SyntheticGenerator for StaticSyntheticGenerator {
    fn generate(
        &self,
        _artifact_text: &str,
        _artifact_type: &str,
        _num_cases: usize,
    ) -> Result<String> {
        Ok(self.output.clone())
    }
}

/// Rubric judge returning scripted results by output, task, or fallback.
#[derive(Debug, Clone, Default)]
pub struct ScriptedJudge {
    by_output: BTreeMap<String, JudgeResult>,
    by_task: BTreeMap<String, JudgeResult>,
    fallback: Option<JudgeResult>,
}

impl ScriptedJudge {
    /// Create a judge with no scripted results.
    pub fn new() -> Self {
        Self::default()
    }

    /// Map one exact agent output to a result.
    pub fn with_output_result(mut self, output: impl Into<String>, result: JudgeResult) -> Self {
        self.by_output.insert(output.into(), result);
        self
    }

    /// Map one exact task input to a result.
    pub fn with_task_result(mut self, task_input: impl Into<String>, result: JudgeResult) -> Self {
        self.by_task.insert(task_input.into(), result);
        self
    }

    /// Set the fallback result returned when no exact key matches.
    pub fn with_fallback(mut self, result: JudgeResult) -> Self {
        self.fallback = Some(result);
        self
    }
}

impl RubricJudge for ScriptedJudge {
    fn evaluate(&self, request: &JudgeRequest<'_>) -> std::result::Result<JudgeResult, GatesError> {
        if let Some(result) = self.by_output.get(request.agent_output) {
            return Ok(result.clone());
        }
        if let Some(result) = self.by_task.get(request.task_input) {
            return Ok(result.clone());
        }
        if let Some(result) = &self.fallback {
            return Ok(result.clone());
        }
        Err(GatesError::Value(
            "no scripted judge result for request".to_owned(),
        ))
    }
}

/// Candidate test gate returning one fixed constraint result.
#[derive(Debug, Clone)]
pub struct StaticTestGate {
    result: ConstraintResult,
    calls: usize,
}

impl StaticTestGate {
    /// Return the wrapped constraint result for every call.
    pub fn new(result: ConstraintResult) -> Self {
        Self { result, calls: 0 }
    }

    /// Build a passing test gate.
    pub fn passing() -> Self {
        Self::new(ConstraintResult::pass("test_suite", "All tests passed"))
    }

    /// Build a failing test gate.
    pub fn failing(message: impl Into<String>) -> Self {
        Self::new(ConstraintResult::fail("test_suite", message))
    }

    /// Return how many times the gate was invoked.
    pub fn calls(&self) -> usize {
        self.calls
    }
}

impl CandidateTestGate for StaticTestGate {
    fn test_candidate(
        &mut self,
        _validator: &ConstraintValidator,
        _skill_path: &std::path::Path,
        _baseline_full: &str,
        _evolved_full: &str,
    ) -> ConstraintResult {
        self.calls = self.calls.saturating_add(1);
        self.result.clone()
    }
}

/// Lock a call recorder, recovering the guard if the mutex was poisoned.
fn lock_records(
    records: &Mutex<Vec<(String, String)>>,
) -> std::sync::MutexGuard<'_, Vec<(String, String)>> {
    match records.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}
