//! Deterministic bounded reflective search for skill bodies.
//!
//! The external `gepa` reflection package is not installed on this build host.
//! This implementation therefore builds standard GEPA reflective records itself,
//! using the `"Inputs"`, `"Generated Outputs"`, and `"Feedback"` keys rendered
//! by `PROMPT_TEMPLATE`. It deliberately diverges from the external package's
//! Pareto search: candidates are ranked by validation mean, strict minibatch
//! improvement gates validation, and the earliest candidate wins ties.

#![forbid(unsafe_code)]

use hermes_evolve_core::pyrand::PyRandom;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::{GatesError, GoldExample, MetricScore, Prediction};
use hermes_evolve_lm::LmError;
use hermes_evolve_optimize::OptimizeError;
use hermes_evolve_optimize::proposer::ReflectionLm;
use serde_json::{Value, json};

use crate::error::{PipelineError, Result};
use crate::optimizer::{OptimizeRequest, SkillOptimizer};
use crate::options::OptimizerKind;
use crate::util::usize_to_f64;

const MINIBATCH_LIMIT: usize = 4;

/// Reflective optimizer that searches for a better skill body within a fixed
/// metric-call budget.
pub struct ReflectiveOptimizer<'a> {
    reflection_lm: ReflectionLm<'a>,
}

impl<'a> ReflectiveOptimizer<'a> {
    /// Bind the reflection language model used for every proposal.
    pub fn new(reflection_lm: ReflectionLm<'a>) -> Self {
        Self { reflection_lm }
    }
}

#[derive(Debug)]
struct Candidate {
    body: String,
    validation_mean: f64,
}

#[derive(Debug)]
struct FeedbackRecord {
    input: String,
    output: String,
    score: MetricScore,
}

#[derive(Debug)]
struct Evaluation {
    records: Vec<FeedbackRecord>,
    mean: f64,
}

impl SkillOptimizer for ReflectiveOptimizer<'_> {
    fn optimize(&mut self, request: &mut OptimizeRequest<'_>) -> Result<String> {
        if request.optimizer == OptimizerKind::Mipro {
            return Err(PipelineError::Optimizer(
                "mipro optimizer is not available in this build".to_owned(),
            ));
        }

        let example_count = request
            .train
            .len()
            .checked_add(request.val.len())
            .ok_or_else(|| optimizer_error("reflective optimizer dataset size overflow"))?;
        let budget = request
            .iterations
            .checked_mul(example_count)
            .ok_or_else(|| optimizer_error("reflective optimizer metric budget overflow"))?;
        if request.val.is_empty() {
            return Err(optimizer_error(
                "reflective optimizer requires a non-empty validation split",
            ));
        }
        if budget < request.val.len() {
            return Err(optimizer_error(
                "reflective optimizer budget is too small for baseline validation",
            ));
        }

        let mut calls_made = 0_usize;
        let baseline = evaluate_batch(
            request,
            request.baseline_body,
            request.val,
            budget,
            &mut calls_made,
        )?;
        let mut candidates = vec![Candidate {
            body: request.baseline_body.to_owned(),
            validation_mean: baseline.mean,
        }];
        if request.train.is_empty() {
            return Ok(request.baseline_body.to_owned());
        }

        let minibatch_size = request.train.len().min(MINIBATCH_LIMIT);
        let reserve = minibatch_size
            .checked_mul(2)
            .and_then(|calls| calls.checked_add(request.val.len()))
            .ok_or_else(|| optimizer_error("reflective optimizer iteration reserve overflow"))?;
        let mut rng = PyRandom::from_seed_u64(request.seed);

        loop {
            if calls_made.saturating_add(reserve) > budget {
                break;
            }

            let parent_index = best_candidate(&candidates)?;
            let parent_body = candidates
                .get(parent_index)
                .map(|candidate| candidate.body.clone())
                .ok_or_else(|| optimizer_error("reflective optimizer lost its parent candidate"))?;
            let minibatch = sample_minibatch(&mut rng, request.train, minibatch_size)?;
            let parent =
                evaluate_batch(request, &parent_body, &minibatch, budget, &mut calls_made)?;
            if parent
                .records
                .iter()
                .all(|record| record.score.score >= 1.0)
            {
                continue;
            }

            let feedback_records = parent
                .records
                .iter()
                .map(|record| {
                    json!({
                        "Inputs": record.input,
                        "Generated Outputs": record.output,
                        "Feedback": record.score.feedback,
                    })
                })
                .collect::<Vec<Value>>();
            let proposal = request
                .proposer
                .propose_component(&self.reflection_lm, &parent_body, &feedback_records)
                .map_err(map_optimize_error)?;
            let Some(child_body) = proposal else {
                continue;
            };
            if child_body == parent_body {
                continue;
            }

            let child = evaluate_batch(request, &child_body, &minibatch, budget, &mut calls_made)?;
            if child.mean > parent.mean {
                let validation =
                    evaluate_batch(request, &child_body, request.val, budget, &mut calls_made)?;
                candidates.push(Candidate {
                    body: child_body,
                    validation_mean: validation.mean,
                });
            }
        }

        let best_index = best_candidate(&candidates)?;
        candidates
            .get(best_index)
            .map(|candidate| candidate.body.clone())
            .ok_or_else(|| optimizer_error("reflective optimizer lost its best candidate"))
    }
}

fn evaluate_batch(
    request: &OptimizeRequest<'_>,
    body: &str,
    examples: &[EvalExample],
    budget: usize,
    calls_made: &mut usize,
) -> Result<Evaluation> {
    let reserved = calls_made
        .checked_add(examples.len())
        .ok_or_else(|| optimizer_error("reflective optimizer metric call count overflow"))?;
    if reserved > budget {
        return Err(optimizer_error(
            "reflective optimizer refused to exceed its metric call budget",
        ));
    }

    let mut records = Vec::with_capacity(examples.len());
    for example in examples {
        *calls_made = calls_made
            .checked_add(1)
            .ok_or_else(|| optimizer_error("reflective optimizer metric call count overflow"))?;
        let output = request
            .predictor
            .predict(body, &example.task_input)
            .map_err(|error| map_predictor_error(&error))?;
        let gold = GoldExample::new(
            example.task_input.clone(),
            example.expected_behavior.clone(),
        );
        let prediction = Prediction::new(output.clone());
        let score = request
            .metric
            .evaluate(&gold, &prediction)
            .map_err(|error| map_metric_error(&error))?;
        if !score.score.is_finite() || !(0.0..=1.0).contains(&score.score) {
            return Err(optimizer_error(
                "reflective optimizer received an invalid metric score",
            ));
        }
        records.push(FeedbackRecord {
            input: example.task_input.clone(),
            output,
            score,
        });
    }
    let mean = mean_score(&records)?;
    Ok(Evaluation { records, mean })
}

fn mean_score(records: &[FeedbackRecord]) -> Result<f64> {
    if records.is_empty() {
        return Err(optimizer_error(
            "reflective optimizer cannot average an empty evaluation",
        ));
    }
    let mut sum = 0.0_f64;
    for record in records {
        let score = record.score.score;
        if !score.is_finite() {
            return Err(optimizer_error(
                "reflective optimizer received a non-finite score",
            ));
        }
        sum += score;
        if !sum.is_finite() {
            return Err(optimizer_error(
                "reflective optimizer score sum is non-finite",
            ));
        }
    }
    let mean = sum / usize_to_f64(records.len());
    if mean.is_finite() {
        Ok(mean)
    } else {
        Err(optimizer_error(
            "reflective optimizer mean score is non-finite",
        ))
    }
}

fn best_candidate(candidates: &[Candidate]) -> Result<usize> {
    let first = candidates
        .first()
        .ok_or_else(|| optimizer_error("reflective optimizer has no candidates"))?;
    if !first.validation_mean.is_finite() {
        return Err(optimizer_error(
            "reflective optimizer candidate mean is non-finite",
        ));
    }
    let mut best_index = 0_usize;
    let mut best_mean = first.validation_mean;
    for (index, candidate) in candidates.iter().enumerate().skip(1) {
        if !candidate.validation_mean.is_finite() {
            return Err(optimizer_error(
                "reflective optimizer candidate mean is non-finite",
            ));
        }
        if candidate.validation_mean > best_mean {
            best_index = index;
            best_mean = candidate.validation_mean;
        }
    }
    Ok(best_index)
}

fn sample_minibatch(
    rng: &mut PyRandom,
    train: &[EvalExample],
    count: usize,
) -> Result<Vec<EvalExample>> {
    if count == 0 || count > train.len() {
        return Err(optimizer_error(
            "reflective optimizer minibatch size is outside the training split",
        ));
    }
    let mut pool = (0..train.len()).collect::<Vec<usize>>();
    let mut minibatch = Vec::with_capacity(count);
    for offset in 0..count {
        let remaining = train
            .len()
            .checked_sub(offset)
            .ok_or_else(|| optimizer_error("reflective optimizer sample bound underflow"))?;
        let bound = u64::try_from(remaining)
            .map_err(|_| optimizer_error("reflective optimizer sample bound overflow"))?;
        let draw = rng
            .randbelow(bound)
            .map_err(|error| optimizer_error(error.to_string()))?;
        let index = usize::try_from(draw)
            .map_err(|_| optimizer_error("reflective optimizer sample index overflow"))?;
        let last = remaining
            .checked_sub(1)
            .ok_or_else(|| optimizer_error("reflective optimizer sample index underflow"))?;
        pool.swap(index, last);
        let selected = pool
            .get(last)
            .copied()
            .ok_or_else(|| optimizer_error("reflective optimizer sample index is invalid"))?;
        let example = train
            .get(selected)
            .cloned()
            .ok_or_else(|| optimizer_error("reflective optimizer training index is invalid"))?;
        minibatch.push(example);
    }
    Ok(minibatch)
}

fn map_predictor_error(error: &LmError) -> PipelineError {
    if matches!(error, LmError::BudgetExhausted { .. }) {
        PipelineError::BudgetExhausted(error.to_string())
    } else {
        optimizer_error(error.to_string())
    }
}

fn map_optimize_error(error: OptimizeError) -> PipelineError {
    if matches!(&error, OptimizeError::Lm(LmError::BudgetExhausted { .. })) {
        PipelineError::BudgetExhausted(error.to_string())
    } else {
        error.into()
    }
}

fn map_metric_error(error: &GatesError) -> PipelineError {
    let message = error.to_string();
    if message.contains("LM budget exhausted") || message.contains("BudgetExhausted") {
        PipelineError::BudgetExhausted(message)
    } else {
        PipelineError::Judge(message)
    }
}

fn optimizer_error(message: impl Into<String>) -> PipelineError {
    PipelineError::Optimizer(message.into())
}
