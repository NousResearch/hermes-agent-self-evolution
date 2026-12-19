//! Rubric-based judging with configurable models and length penalties.

use hermes_evolve_core::config::EvolutionConfig;

use crate::error::{GatesError, Result};
use crate::fitness::{FitnessScore, ScoreValue, at_most, score_value_ref};
use crate::pycompat::{trim_python, usize_to_f64};

/// Inputs supplied to a rubric judge for one candidate output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JudgeRequest<'a> {
    /// The task the agent was given.
    pub task_input: &'a str,
    /// Rubric describing what a good response looks like.
    pub expected_behavior: &'a str,
    /// The agent's actual response.
    pub agent_output: &'a str,
}

/// Raw judge fields before range validation and score normalization.
#[derive(Debug, Clone, PartialEq)]
pub struct JudgeResult {
    /// Raw correctness score.
    pub correctness: ScoreValue,
    /// Raw procedure-following score.
    pub procedure_following: ScoreValue,
    /// Raw conciseness score.
    pub conciseness: ScoreValue,
    /// Textual feedback for reflective mutation.
    pub feedback: Option<String>,
}

/// Scores one candidate output against a rubric.
pub trait RubricJudge {
    /// Evaluate the request and return the raw judge fields.
    fn evaluate(&self, request: &JudgeRequest<'_>) -> Result<JudgeResult>;
}

/// Rubric-based judge scorer with length penalty support.
pub struct LLMJudge {
    config: EvolutionConfig,
    judge: Box<dyn RubricJudge>,
}

impl LLMJudge {
    /// Build a judge from configuration and a rubric evaluator.
    pub fn new(config: EvolutionConfig, judge: impl RubricJudge + 'static) -> Self {
        Self {
            config,
            judge: Box::new(judge),
        }
    }

    /// Build a judge from an already boxed rubric evaluator.
    pub fn from_boxed(config: EvolutionConfig, judge: Box<dyn RubricJudge>) -> Self {
        Self { config, judge }
    }

    /// Configuration held by this judge.
    pub fn config(&self) -> &EvolutionConfig {
        &self.config
    }

    /// Model identifier used for judging.
    ///
    /// The judge model is preferred; when it is empty the evaluation model is
    /// used, matching the reference temperature-zero judge selection.
    pub fn model(&self) -> &str {
        if self.config.judge_model.is_empty() {
            self.config.eval_model.as_str()
        } else {
            self.config.judge_model.as_str()
        }
    }

    /// Score one agent output and apply the length penalty.
    pub fn score(
        &self,
        task_input: &str,
        expected_behavior: &str,
        agent_output: &str,
        artifact_size: Option<usize>,
        max_size: Option<usize>,
    ) -> Result<FitnessScore> {
        let request = JudgeRequest {
            task_input,
            expected_behavior,
            agent_output,
        };
        let result = self.judge.evaluate(&request)?;
        score_judge_result(&result, artifact_size, max_size)
    }
}

/// Validate raw judge dimensions and produce a normalized fitness score.
pub fn score_judge_result(
    result: &JudgeResult,
    artifact_size: Option<usize>,
    max_size: Option<usize>,
) -> Result<FitnessScore> {
    let dimensions = [
        &result.correctness,
        &result.procedure_following,
        &result.conciseness,
    ];
    for value in dimensions {
        let numeric = judge_dimension(value)?;
        if !(0.0..=1.0).contains(&numeric) {
            return Err(GatesError::Value(
                "Judge dimensions must be in [0, 1]".to_owned(),
            ));
        }
    }
    Ok(FitnessScore {
        correctness: score_value_ref(&result.correctness),
        procedure_following: score_value_ref(&result.procedure_following),
        conciseness: score_value_ref(&result.conciseness),
        length_penalty: length_penalty(artifact_size, max_size),
        feedback: result.feedback.clone().unwrap_or_default(),
    })
}

/// Coerce one raw dimension to a float for range validation.
fn judge_dimension(value: &ScoreValue) -> Result<f64> {
    match value {
        ScoreValue::Bool(flag) => Ok(if *flag { 1.0 } else { 0.0 }),
        ScoreValue::Number(number) => Ok(*number),
        ScoreValue::Text(text) => trim_python(text)
            .parse::<f64>()
            .map_err(|_| GatesError::Value(format!("could not convert string to float: '{text}'"))),
    }
}

/// Compute the length penalty for an artifact size relative to a maximum.
///
/// The penalty is zero up to 90% of `max_size`, then ramps at three times the
/// overshoot fraction, capped at 0.3. Missing sizes and a zero maximum yield
/// no penalty.
pub fn length_penalty(artifact_size: Option<usize>, max_size: Option<usize>) -> f64 {
    let (Some(size), Some(maximum)) = (artifact_size, max_size) else {
        return 0.0;
    };
    if maximum == 0 {
        return 0.0;
    }
    let ratio = usize_to_f64(size) / usize_to_f64(maximum);
    if ratio > 0.9 {
        at_most((ratio - 0.9) * 3.0, 0.3)
    } else {
        0.0
    }
}
