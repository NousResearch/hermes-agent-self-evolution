//! Deterministic bounded reflective search for skill bodies.
//!
//! Both optimizer choices produce complete replacement instruction bodies. GEPA
//! uses standard reflective feedback records, and MIPRO selects through the same
//! bounded whole-instruction proposal path. This Rust search does not reproduce
//! the external packages' Pareto or surrogate-model scheduling.

#![forbid(unsafe_code)]

use hermes_evolve_core::pyrand::PyRandom;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::{GatesError, GoldExample, MetricScore, Prediction};
use hermes_evolve_lm::LmError;
use hermes_evolve_optimize::OptimizeError;
use hermes_evolve_optimize::gepa_budget::{GepaBudget, MINIBATCH, MetricPhase};
use hermes_evolve_optimize::proposer::ReflectionLm;
use hermes_evolve_optimize::skill_module::CountedSkillModule;
use hermes_evolve_text::constraints::char_count;
use serde_json::{Value, json};

use crate::error::{PipelineError, Result};
use crate::optimizer::{OptimizeRequest, SkillOptimizer};
use crate::options::OptimizerKind;
use crate::util::usize_to_f64;

const MIPRO_MINIBATCH_LIMIT: usize = 4;
const MAX_FEEDBACK_BYTES: usize = 16 * 1024;

/// Reflective optimizer that searches for a better skill body within a fixed
/// logical evaluation budget.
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
    example: EvalExample,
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
        match request.optimizer {
            OptimizerKind::Gepa => self.optimize_gepa(request),
            OptimizerKind::Mipro => self.optimize_mipro(request),
        }
    }
}

impl ReflectiveOptimizer<'_> {
    fn optimize_gepa(&mut self, request: &mut OptimizeRequest<'_>) -> Result<String> {
        let limit = request
            .gepa_budget
            .as_deref()
            .map(GepaBudget::limit)
            .ok_or_else(|| optimizer_error("GEPA needs an evaluation budget"))?;
        let reserve = request
            .gepa_budget
            .as_deref()
            .map(GepaBudget::reserve)
            .ok_or_else(|| optimizer_error("GEPA needs an evaluation budget"))?;
        let budget = request.gepa_budget.take();
        let result = self.search(request, limit, reserve, MINIBATCH, true, budget.as_deref());
        request.gepa_budget = budget;
        result
    }

    fn optimize_mipro(&mut self, request: &mut OptimizeRequest<'_>) -> Result<String> {
        let validation = validation_examples(request);
        let minibatch_size = request.train.len().min(MIPRO_MINIBATCH_LIMIT);
        let minibatches = minibatch_size.checked_mul(2).ok_or_else(|| {
            optimizer_error("reflective optimizer MIPRO iteration reserve overflow")
        })?;
        let reserve = minibatches
            .checked_add(validation.len())
            .ok_or_else(|| optimizer_error("reflective optimizer MIPRO reserve overflow"))?;
        let limit = validation
            .len()
            .checked_add(reserve)
            .ok_or_else(|| optimizer_error("reflective optimizer MIPRO budget overflow"))?;
        self.search(request, limit, reserve, minibatch_size, false, None)
    }

    fn search(
        &mut self,
        request: &mut OptimizeRequest<'_>,
        limit: usize,
        reserve: usize,
        minibatch_size: usize,
        repeat_feedback: bool,
        gepa_budget: Option<&GepaBudget>,
    ) -> Result<String> {
        let validation = if request.val.is_empty() {
            request.train
        } else {
            request.val
        };
        if validation.is_empty() || request.train.is_empty() || minibatch_size == 0 {
            return Err(optimizer_error(
                "reflective optimizer requires nonempty training and validation examples",
            ));
        }
        let mut calls_made = 0_usize;
        let baseline_result = evaluate_batch(
            request,
            request.baseline_body,
            validation,
            limit,
            &mut calls_made,
            gepa_budget,
        );
        if baseline_result.is_err()
            && let Some(budget) = gepa_budget
        {
            budget.abandon_baseline();
        }
        let baseline = baseline_result?;
        let mut best = Candidate {
            body: request.baseline_body.to_owned(),
            validation_mean: baseline.mean,
        };
        let mut rng = PyRandom::from_seed_u64(request.seed);

        loop {
            let should_stop = match gepa_budget {
                Some(budget) => budget.should_stop(calls_made),
                None => calls_made.saturating_add(reserve) > limit,
            };
            if should_stop {
                break;
            }

            let parent_body = best.body.clone();
            let minibatch = sample_minibatch(&mut rng, request.train, minibatch_size)?;
            let mut parent = evaluate_batch(
                request,
                &parent_body,
                &minibatch,
                limit,
                &mut calls_made,
                gepa_budget,
            )?;
            if parent
                .records
                .iter()
                .all(|record| record.score.score >= 1.0)
            {
                continue;
            }
            if repeat_feedback {
                refresh_feedback(request, &mut parent.records, gepa_budget)?;
            }
            let feedback_records = parent
                .records
                .iter()
                .map(|record| {
                    json!({
                        "Inputs": bounded_feedback_text(&record.example.task_input),
                        "Generated Outputs": bounded_feedback_text(&record.output),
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
            // The proposer budget counts characters, so a multi-byte body
            // must never be dropped for its UTF-8 byte length.
            if child_body == parent_body || char_count(&child_body) > request.proposer.max_chars() {
                continue;
            }

            let child = evaluate_batch(
                request,
                &child_body,
                &minibatch,
                limit,
                &mut calls_made,
                gepa_budget,
            )?;
            if child.mean > parent.mean {
                let validation = evaluate_batch(
                    request,
                    &child_body,
                    validation,
                    limit,
                    &mut calls_made,
                    gepa_budget,
                )?;
                if validation.mean > best.validation_mean {
                    best = Candidate {
                        body: child_body,
                        validation_mean: validation.mean,
                    };
                }
            }
        }

        Ok(best.body)
    }
}

fn validation_examples<'a>(request: &OptimizeRequest<'a>) -> &'a [EvalExample] {
    if request.val.is_empty() {
        request.train
    } else {
        request.val
    }
}

fn evaluate_batch(
    request: &OptimizeRequest<'_>,
    body: &str,
    examples: &[EvalExample],
    limit: usize,
    calls_made: &mut usize,
    gepa_budget: Option<&GepaBudget>,
) -> Result<Evaluation> {
    if let Some(budget) = gepa_budget {
        budget
            .begin_batch(examples.len())
            .map_err(map_optimize_error)?;
    } else {
        let reserved = calls_made
            .checked_add(examples.len())
            .ok_or_else(|| optimizer_error("reflective optimizer metric call count overflow"))?;
        if reserved > limit {
            return Err(optimizer_error(
                "reflective optimizer refused to exceed its logical evaluation limit",
            ));
        }
    }

    let result = evaluate_slots(request, body, examples, calls_made, gepa_budget);
    if let Some(budget) = gepa_budget {
        budget.complete_batch();
    }
    result
}

fn evaluate_slots(
    request: &OptimizeRequest<'_>,
    body: &str,
    examples: &[EvalExample],
    calls_made: &mut usize,
    gepa_budget: Option<&GepaBudget>,
) -> Result<Evaluation> {
    let student = gepa_budget
        .and_then(GepaBudget::task_starts)
        .map(|starts| CountedSkillModule::new(body, starts));
    let mut records = Vec::with_capacity(examples.len());
    for example in examples {
        *calls_made = calls_made
            .checked_add(1)
            .ok_or_else(|| optimizer_error("reflective optimizer metric call count overflow"))?;
        if let Some(budget) = gepa_budget {
            budget.start_slot().map_err(map_optimize_error)?;
        }
        let output = match &student {
            Some(student) => student
                .forward(request.predictor, &example.task_input)
                .map_err(map_optimize_error)?,
            None => request
                .predictor
                .predict(body, &example.task_input)
                .map_err(|error| map_predictor_error(&error))?,
        };
        let score = evaluate_metric(request, example, &output, MetricPhase::Scoring, gepa_budget)?;
        records.push(FeedbackRecord {
            example: example.clone(),
            output,
            score,
        });
    }
    let mean = mean_score(&records)?;
    Ok(Evaluation { records, mean })
}

fn evaluate_metric(
    request: &OptimizeRequest<'_>,
    example: &EvalExample,
    output: &str,
    phase: MetricPhase,
    gepa_budget: Option<&GepaBudget>,
) -> Result<MetricScore> {
    if let Some(budget) = gepa_budget {
        budget.metric_started(phase).map_err(map_optimize_error)?;
    }
    let gold = GoldExample::new(
        example.task_input.clone(),
        example.expected_behavior.clone(),
    );
    let prediction = Prediction::new(output.to_owned());
    let mut score = match request.metric.evaluate(&gold, &prediction) {
        Ok(score) => score,
        Err(error) => {
            if let Some(budget) = gepa_budget {
                budget.metric_raised().map_err(map_optimize_error)?;
            }
            return Err(map_metric_error(&error));
        }
    };
    if !score.score.is_finite() || !(0.0..=1.0).contains(&score.score) {
        return Err(optimizer_error(
            "reflective optimizer received an invalid metric score",
        ));
    }
    score.feedback = bounded_feedback_text(&score.feedback);
    Ok(score)
}

fn refresh_feedback(
    request: &OptimizeRequest<'_>,
    records: &mut [FeedbackRecord],
    gepa_budget: Option<&GepaBudget>,
) -> Result<()> {
    for record in records {
        let feedback = evaluate_metric(
            request,
            &record.example,
            &record.output,
            MetricPhase::Feedback,
            gepa_budget,
        )?;
        record.score.feedback = feedback.feedback;
    }
    Ok(())
}

/// Truncate feedback text at a UTF-8 boundary without exceeding the byte ceiling.
fn bounded_feedback_text(text: &str) -> String {
    if text.len() <= MAX_FEEDBACK_BYTES {
        return text.to_owned();
    }
    let mut end = MAX_FEEDBACK_BYTES;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).map_or_else(String::new, str::to_owned)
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

fn sample_minibatch(
    rng: &mut PyRandom,
    train: &[EvalExample],
    count: usize,
) -> Result<Vec<EvalExample>> {
    if count == 0 || train.is_empty() {
        return Err(optimizer_error(
            "reflective optimizer minibatch size is outside the training split",
        ));
    }
    if count > train.len() {
        let mut padded = Vec::with_capacity(count);
        for _ in 0..count {
            let bound = u64::try_from(train.len())
                .map_err(|_| optimizer_error("reflective optimizer sample bound overflow"))?;
            let draw = rng
                .randbelow(bound)
                .map_err(|error| optimizer_error(error.to_string()))?;
            let index = usize::try_from(draw)
                .map_err(|_| optimizer_error("reflective optimizer sample index overflow"))?;
            let example = train
                .get(index)
                .cloned()
                .ok_or_else(|| optimizer_error("reflective optimizer training index is invalid"))?;
            padded.push(example);
        }
        return Ok(padded);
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
    match error {
        GatesError::BudgetExhausted(message) => PipelineError::BudgetExhausted(message.clone()),
        _ => PipelineError::Judge(error.to_string()),
    }
}

fn optimizer_error(message: impl Into<String>) -> PipelineError {
    PipelineError::Optimizer(message.into())
}
