//! GEPA-compatible skill fitness metrics.

use serde::{Deserialize, Serialize};

use crate::error::{GatesError, Result};
use crate::fitness::{
    FitnessScore, Fraction, at_least_zero, at_most, canonical_object, exact_target,
    heuristic_ratio, heuristic_score,
};
use crate::judge::LLMJudge;
use crate::pycompat::trim_python;

/// One labeled example used to score a candidate response.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GoldExample {
    /// The task the agent was given.
    pub task_input: String,
    /// Expected-behavior rubric or literal answer label.
    pub expected_behavior: String,
}

impl GoldExample {
    /// Build a labeled example.
    pub fn new(task_input: impl Into<String>, expected_behavior: impl Into<String>) -> Self {
        Self {
            task_input: task_input.into(),
            expected_behavior: expected_behavior.into(),
        }
    }
}

/// A candidate response presented to a fitness metric.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Prediction {
    /// The response text; an empty string models a missing or blank output.
    pub output: String,
}

impl Prediction {
    /// Build a candidate response.
    pub fn new(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
        }
    }
}

/// Score and feedback produced by a skill fitness metric.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricScore {
    /// Clamped score in `[0, 1]`.
    pub score: f64,
    /// Textual feedback for reflective mutation or diagnostics.
    pub feedback: String,
}

/// Fitness metric over candidate skill outputs.
///
/// The metric selects one of three reference scoring paths: literal
/// `exact:`/`json:` targets, rubric judging through an [`LLMJudge`], or
/// offline keyword overlap.
#[derive(Default)]
pub struct SkillMetric {
    judge: Option<LLMJudge>,
    artifact_size: Option<usize>,
    max_size: Option<usize>,
    exact: bool,
    holdout: bool,
}

impl SkillMetric {
    /// Build a metric from an optional judge, size bounds, and exact mode.
    pub fn new(
        judge: Option<LLMJudge>,
        artifact_size: Option<usize>,
        max_size: Option<usize>,
        exact: bool,
    ) -> Self {
        Self {
            judge,
            artifact_size,
            max_size,
            exact,
            holdout: false,
        }
    }

    /// Build the heuristic keyword-overlap metric with no judge.
    pub fn heuristic() -> Self {
        Self::default()
    }

    /// Build the literal-answer metric.
    pub fn exact() -> Self {
        Self {
            exact: true,
            ..Self::default()
        }
    }

    /// Attach a rubric judge to this metric.
    pub fn with_judge(mut self, judge: LLMJudge) -> Self {
        self.judge = Some(judge);
        self
    }

    /// Set the artifact size and maximum size used for the length penalty.
    pub fn with_size_bounds(mut self, artifact_size: usize, max_size: usize) -> Self {
        self.artifact_size = Some(artifact_size);
        self.max_size = Some(max_size);
        self
    }

    /// Select literal-answer scoring.
    pub fn with_exact(mut self, exact: bool) -> Self {
        self.exact = exact;
        self
    }

    /// Enable exact holdout scoring through [`Self::holdout_score`].
    ///
    /// Judge metrics preserve their decimal composite and heuristic metrics
    /// preserve keyword ratios as exact fractions; literal `exact` labels keep
    /// ordinary float scoring because they carry no rounding to preserve.
    pub fn with_holdout(mut self, holdout: bool) -> Self {
        self.holdout = holdout;
        self
    }

    /// Report whether exact holdout scoring is enabled.
    pub fn is_holdout(&self) -> bool {
        self.holdout
    }

    /// Report whether this metric compares literal exact or JSON labels.
    pub fn is_exact(&self) -> bool {
        self.exact
    }

    /// Report whether the attached judge recorded any rejected evaluation.
    pub fn judge_failed(&self) -> bool {
        self.judge.as_ref().is_some_and(LLMJudge::failed)
    }

    /// Score one holdout prediction exactly, without mixing in float rounding.
    ///
    /// Judge metrics return the exact decimal composite and judge-less
    /// heuristic metrics return the exact keyword ratio. Never pass a holdout
    /// metric to the optimizer; use [`Self::evaluate`] instead.
    pub fn holdout_score(&self, gold: &GoldExample, prediction: &Prediction) -> Result<Fraction> {
        self.holdout_score_with_fitness(gold, prediction)
            .map(|(score, _)| score)
    }

    /// Score one holdout prediction and retain the judge dimensions when used.
    ///
    /// The returned fitness score lets an opt-in evidence recorder persist the
    /// exact judge fields without asking the judge twice. Heuristic metrics
    /// return `None` because no model judgment contributed to the score.
    pub fn holdout_score_with_fitness(
        &self,
        gold: &GoldExample,
        prediction: &Prediction,
    ) -> Result<(Fraction, Option<FitnessScore>)> {
        if !self.holdout || self.exact {
            return Err(GatesError::Value(
                "Holdout scoring requires a judge or heuristic metric".to_owned(),
            ));
        }
        if trim_python(&prediction.output).is_empty() {
            return Ok((Fraction::zero(), None));
        }
        let Some(judge) = &self.judge else {
            return Ok((
                heuristic_ratio(&gold.expected_behavior, &prediction.output),
                None,
            ));
        };
        let fitness = judge.score(
            &gold.task_input,
            &gold.expected_behavior,
            &prediction.output,
            self.artifact_size,
            self.max_size,
        )?;
        let score = fitness.holdout_composite()?;
        Ok((score, Some(fitness)))
    }

    /// Score one prediction, returning both the clamped score and feedback.
    pub fn evaluate(&self, gold: &GoldExample, prediction: &Prediction) -> Result<MetricScore> {
        if self.holdout {
            return Err(GatesError::Value(
                "Holdout metrics require holdout_score; optimization scoring is refused".to_owned(),
            ));
        }
        let agent_output = prediction.output.as_str();
        if self.exact {
            return Self::evaluate_exact(&gold.expected_behavior, agent_output);
        }
        if trim_python(agent_output).is_empty() {
            return Self::finish(0.0, "The response was empty.".to_owned());
        }
        let (score, feedback) = match &self.judge {
            Some(judge) => {
                let result = judge.score(
                    &gold.task_input,
                    &gold.expected_behavior,
                    agent_output,
                    self.artifact_size,
                    self.max_size,
                )?;
                (result.composite(), result.feedback)
            }
            None => heuristic_score(&gold.expected_behavior, agent_output),
        };
        Self::finish(score, feedback)
    }

    /// Score one prediction, returning only the clamped score.
    pub fn score(&self, gold: &GoldExample, prediction: &Prediction) -> Result<f64> {
        self.evaluate(gold, prediction).map(|result| result.score)
    }

    /// Evaluate a literal target label against the candidate output.
    fn evaluate_exact(expected: &str, agent_output: &str) -> Result<MetricScore> {
        let target = exact_target(expected)?;
        if trim_python(agent_output).is_empty() {
            return Err(GatesError::Value("Missing exact response".to_owned()));
        }
        let actual = trim_python(agent_output);
        if expected.starts_with("json:") {
            let canonical = canonical_object(actual).ok();
            if canonical.as_deref() == Some(target.as_str()) {
                return Self::finish(1.0, "Exact match.".to_owned());
            }
            let feedback = if canonical.is_none() {
                "Return only a JSON object, no prose, duplicate keys or decimal numbers."
            } else {
                "Check the requested keys, types and values; omit extra fields."
            };
            return Self::finish(0.0, feedback.to_owned());
        }
        if actual == target.as_str() {
            return Self::finish(1.0, "Exact match.".to_owned());
        }
        let feedback = if agent_output.contains(target.as_str()) {
            "The target string occurs inside extra text. Return only the answer, no explanation."
        } else {
            "Returned a different value. Check the task and return the literal answer only."
        };
        Self::finish(0.0, feedback.to_owned())
    }

    /// Reject non-finite scores and clamp finite scores into `[0, 1]`.
    fn finish(score: f64, feedback: String) -> Result<MetricScore> {
        if !score.is_finite() {
            return Err(GatesError::Value("Non-finite score".to_owned()));
        }
        Ok(MetricScore {
            score: at_most(at_least_zero(score), 1.0),
            feedback,
        })
    }
}

/// Build a skill fitness metric from an optional judge, size inputs, and mode.
pub fn make_skill_metric(
    judge: Option<LLMJudge>,
    artifact_size: Option<usize>,
    max_size: Option<usize>,
    exact: bool,
) -> SkillMetric {
    SkillMetric::new(judge, artifact_size, max_size, exact)
}

/// Build an exact holdout metric; never use it for optimization.
///
/// With a judge the metric preserves decimal composites; without one it
/// preserves heuristic keyword ratios. Both stay exact fractions.
pub fn make_skill_metric_holdout(
    judge: Option<LLMJudge>,
    artifact_size: Option<usize>,
    max_size: Option<usize>,
) -> SkillMetric {
    SkillMetric::new(judge, artifact_size, max_size, false).with_holdout(true)
}

/// Return the backwards-compatible heuristic metric without model calls.
pub fn skill_fitness_metric() -> SkillMetric {
    SkillMetric::heuristic()
}
