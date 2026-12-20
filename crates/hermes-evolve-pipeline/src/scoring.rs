//! Paired holdout scoring with per-unit randomized arm order.

use std::collections::BTreeMap;

use hermes_evolve_core::pyrand::PyRandom;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::{Fraction, GatesError, GoldExample, Prediction, SkillMetric};
use hermes_evolve_lm::LmError;
use hermes_evolve_optimize::skill_module::{SkillModule, SkillPredictor};

use crate::dataset::{HoldoutUnit, validate_examples_limits};

/// Failure raised while scoring holdout examples.
pub(crate) enum ScoreFailure {
    /// The shared call or wall-clock budget was exhausted.
    BudgetExhausted,
    /// The scorer or metric failed with an exception-style category.
    Failed(String),
}

impl ScoreFailure {
    /// Build a non-budget failure category.
    fn failed(type_name: impl Into<String>) -> Self {
        Self::Failed(type_name.into())
    }
}

/// Pairwise scores and the first arm run for each holdout example.
pub(crate) struct ScoredHoldout {
    /// Baseline score for each holdout example in dataset order.
    pub baseline_scores: Vec<f64>,
    /// Candidate score for each holdout example in dataset order.
    pub evolved_scores: Vec<f64>,
    /// Exact baseline scores when the judge holdout metric is active.
    pub baseline_exact_scores: Option<Vec<Fraction>>,
    /// Exact candidate scores when the judge holdout metric is active.
    pub evolved_exact_scores: Option<Vec<Fraction>>,
    /// First arm executed per example: `0` baseline, `1` candidate.
    pub first_arm: Vec<u8>,
}

/// One score in either the ordinary or exact judge-holdout representation.
enum ExampleScore {
    Float(f64),
    Exact(Fraction, f64),
}

/// Score baseline and candidate outputs on the holdout with one order draw per unit.
pub(crate) fn score_pairs(
    baseline_body: &str,
    evolved_body: &str,
    examples: &[EvalExample],
    metric: &SkillMetric,
    units: &[HoldoutUnit],
    seed: u64,
    predictor: &dyn SkillPredictor,
) -> std::result::Result<ScoredHoldout, ScoreFailure> {
    if examples.len() != units.len() {
        return Err(ScoreFailure::failed("ValueError"));
    }
    if validate_examples_limits(examples).is_err() {
        return Err(ScoreFailure::failed("ValueError"));
    }
    let mut rng = PyRandom::from_seed_str(&format!("holdout-order:{seed}"));
    let mut first: BTreeMap<HoldoutUnit, u8> = BTreeMap::new();
    for unit in units {
        if !first.contains_key(unit) {
            let bit = rng
                .getrandbits_u32(1)
                .map_err(|_| ScoreFailure::failed("ValueError"))?;
            let arm = u8::try_from(bit).map_err(|_| ScoreFailure::failed("ValueError"))?;
            first.insert(unit.clone(), arm);
        }
    }
    let exact_holdout = metric.is_holdout();
    let mut baseline_scores = Vec::with_capacity(examples.len());
    let mut evolved_scores = Vec::with_capacity(examples.len());
    let mut baseline_exact_scores = exact_holdout.then(|| Vec::with_capacity(examples.len()));
    let mut evolved_exact_scores = exact_holdout.then(|| Vec::with_capacity(examples.len()));
    let mut first_arm = Vec::with_capacity(examples.len());
    for (example, unit) in examples.iter().zip(units) {
        let arm = first.get(unit).copied().unwrap_or(0);
        first_arm.push(arm);
        let (baseline_score, evolved_score) = if arm == 0 {
            let baseline_score = score_one(predictor, baseline_body, example, metric)?;
            let evolved_score = score_one(predictor, evolved_body, example, metric)?;
            (baseline_score, evolved_score)
        } else {
            let evolved_score = score_one(predictor, evolved_body, example, metric)?;
            let baseline_score = score_one(predictor, baseline_body, example, metric)?;
            (baseline_score, evolved_score)
        };
        match baseline_score {
            ExampleScore::Float(score) => {
                if exact_holdout {
                    return Err(ScoreFailure::failed("ValueError"));
                }
                baseline_scores.push(score);
            }
            ExampleScore::Exact(score, rendered) => {
                let scores = baseline_exact_scores
                    .as_mut()
                    .ok_or_else(|| ScoreFailure::failed("ValueError"))?;
                scores.push(score);
                baseline_scores.push(rendered);
            }
        }
        match evolved_score {
            ExampleScore::Float(score) => {
                if exact_holdout {
                    return Err(ScoreFailure::failed("ValueError"));
                }
                evolved_scores.push(score);
            }
            ExampleScore::Exact(score, rendered) => {
                let scores = evolved_exact_scores
                    .as_mut()
                    .ok_or_else(|| ScoreFailure::failed("ValueError"))?;
                scores.push(score);
                evolved_scores.push(rendered);
            }
        }
    }
    Ok(ScoredHoldout {
        baseline_scores,
        evolved_scores,
        baseline_exact_scores,
        evolved_exact_scores,
        first_arm,
    })
}

/// Execute one module call and score its output against the example rubric.
fn score_one(
    predictor: &dyn SkillPredictor,
    skill_text: &str,
    example: &EvalExample,
    metric: &SkillMetric,
) -> std::result::Result<ExampleScore, ScoreFailure> {
    let module = SkillModule::new(skill_text);
    let output = module
        .forward(predictor, &example.task_input)
        .map_err(|error| match &error {
            LmError::BudgetExhausted { .. } => ScoreFailure::BudgetExhausted,
            _ => ScoreFailure::failed(error.kind()),
        })?;
    if output.trim().is_empty() {
        return Err(ScoreFailure::failed("EvolutionError"));
    }
    let gold = GoldExample::new(
        example.task_input.clone(),
        example.expected_behavior.clone(),
    );
    let prediction = Prediction::new(output);
    if metric.is_holdout() {
        let score = metric
            .holdout_score(&gold, &prediction)
            .map_err(|error| gates_score_failure(&error))?;
        if !score.is_in_unit_interval() {
            return Err(ScoreFailure::failed("ValueError"));
        }
        let rendered = score
            .to_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| ScoreFailure::failed("ValueError"))?;
        return Ok(ExampleScore::Exact(score, rendered));
    }
    let score = metric
        .score(&gold, &prediction)
        .map_err(|error| gates_score_failure(&error))?;
    if !score.is_finite() || !(0.0..=1.0).contains(&score) {
        return Err(ScoreFailure::failed("ValueError"));
    }
    Ok(ExampleScore::Float(score))
}

/// Classify metric errors without exposing judge response contents.
fn gates_score_failure(error: &GatesError) -> ScoreFailure {
    match error {
        GatesError::Value(_) => ScoreFailure::failed("ValueError"),
        GatesError::Runtime(_) => ScoreFailure::failed("RuntimeError"),
        GatesError::BudgetExhausted(_) => ScoreFailure::BudgetExhausted,
    }
}
