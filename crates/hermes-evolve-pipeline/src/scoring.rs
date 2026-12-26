//! Paired holdout scoring with per-unit randomized arm order.

use std::collections::BTreeMap;

use hermes_evolve_core::pyrand::PyRandom;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::{
    FitnessScore, Fraction, GatesError, GoldExample, Prediction, SkillMetric,
};
use hermes_evolve_lm::LmError;
use hermes_evolve_optimize::skill_module::{SkillModule, SkillPredictor};
use serde_json::Value;

use crate::dataset::{HoldoutUnit, validate_examples_limits};
use crate::holdout_evidence::{HoldoutRecorder, float_score_text};

/// Exact measurement in progress when holdout scoring stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HoldoutLocation {
    /// Arm that was running: `baseline` or `evolved`.
    pub arm: &'static str,
    /// One-based position in the loaded holdout split.
    pub case: usize,
    /// `1` when this arm ran first on the case, `2` otherwise.
    pub arm_position: usize,
    /// `response` while running the skill, `grading` while scoring its answer.
    pub phase: &'static str,
}

impl HoldoutLocation {
    /// Build the location for one arm and case before its first step runs.
    const fn new(arm: &'static str, case: usize, arm_position: usize, phase: &'static str) -> Self {
        Self {
            arm,
            case,
            arm_position,
            phase,
        }
    }

    /// Render the location used in the fatal holdout message.
    fn describe(&self) -> String {
        format!("{} arm, case {}, {}", self.arm, self.case, self.phase)
    }
}

/// Failure raised while scoring holdout examples.
#[derive(Debug)]
pub(crate) enum ScoreFailure {
    /// The shared call or wall-clock budget was exhausted.
    BudgetExhausted {
        /// Measurement in progress, when scoring had started.
        location: Option<HoldoutLocation>,
    },
    /// The scorer or metric failed with an exception-style category.
    Failed {
        /// Stable exception-style category recorded in metrics.
        type_name: String,
        /// Whether a timeout caused the error, by error variant only.
        timed_out: bool,
        /// Measurement in progress, when scoring had started.
        location: Option<HoldoutLocation>,
    },
}

impl ScoreFailure {
    /// Build a non-budget failure category.
    fn failed(
        type_name: impl Into<String>,
        timed_out: bool,
        location: Option<HoldoutLocation>,
    ) -> Self {
        Self::Failed {
            type_name: type_name.into(),
            timed_out,
            location,
        }
    }

    /// Build a budget exhaustion failure.
    const fn budget(location: Option<HoldoutLocation>) -> Self {
        Self::BudgetExhausted { location }
    }

    /// Report whether the shared budget stopped the holdout.
    pub(crate) const fn is_budget(&self) -> bool {
        matches!(self, Self::BudgetExhausted { .. })
    }

    /// Return the exception-style category recorded in metrics.
    pub(crate) fn type_name(&self) -> &str {
        match self {
            Self::BudgetExhausted { .. } => "BudgetExhausted",
            Self::Failed { type_name, .. } => type_name,
        }
    }

    /// Report whether a timeout caused this failure, using only its variant.
    pub(crate) const fn timed_out(&self) -> bool {
        matches!(
            self,
            Self::Failed {
                timed_out: true,
                ..
            }
        )
    }

    /// Return the measurement in progress when scoring stopped.
    fn location(&self) -> Option<&HoldoutLocation> {
        match self {
            Self::BudgetExhausted { location } | Self::Failed { location, .. } => location.as_ref(),
        }
    }

    /// Render where scoring stopped for the fatal error message.
    pub(crate) fn describe_location(&self) -> String {
        self.location().map_or_else(
            || "before the first case".to_owned(),
            HoldoutLocation::describe,
        )
    }

    /// Build the metrics record for this incomplete holdout.
    ///
    /// The record holds only the arm, one-based case, arm position, phase and
    /// timeout bit. It never carries an exception message, task text or case ID.
    pub(crate) fn failure_value(&self) -> Value {
        let mut map = serde_json::Map::new();
        if let Some(location) = self.location() {
            map.insert("arm".to_owned(), Value::from(location.arm));
            map.insert(
                "case".to_owned(),
                Value::from(u64::try_from(location.case).unwrap_or(u64::MAX)),
            );
            map.insert(
                "arm_position".to_owned(),
                Value::from(u64::try_from(location.arm_position).unwrap_or(u64::MAX)),
            );
            map.insert("phase".to_owned(), Value::from(location.phase));
        }
        map.insert("timed_out".to_owned(), Value::Bool(self.timed_out()));
        Value::Object(map)
    }
}

/// Pairwise scores and the first arm run for each holdout example.
#[derive(Debug)]
pub(crate) struct ScoredHoldout {
    /// Baseline score for each holdout example in dataset order.
    pub baseline_scores: Vec<f64>,
    /// Candidate score for each holdout example in dataset order.
    pub evolved_scores: Vec<f64>,
    /// Exact baseline scores when the holdout metric stays exact.
    pub baseline_exact_scores: Option<Vec<Fraction>>,
    /// Exact candidate scores when the holdout metric stays exact.
    pub evolved_exact_scores: Option<Vec<Fraction>>,
    /// First arm executed per example: `0` baseline, `1` candidate.
    pub first_arm: Vec<u8>,
}

/// One scored response with the exact value and optional judge dimensions.
struct ExampleScore {
    value: Fraction,
    rendered: f64,
    fitness: Option<FitnessScore>,
    feedback: String,
    response: String,
}

/// Score baseline and candidate outputs on the holdout with one order draw per unit.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn score_pairs(
    baseline_body: &str,
    evolved_body: &str,
    examples: &[EvalExample],
    metric: &SkillMetric,
    units: &[HoldoutUnit],
    seed: u64,
    predictor: &dyn SkillPredictor,
    mut evidence: Option<&mut HoldoutRecorder>,
) -> std::result::Result<ScoredHoldout, ScoreFailure> {
    if examples.len() != units.len() {
        return Err(ScoreFailure::failed("ValueError", false, None));
    }
    if validate_examples_limits(examples).is_err() {
        return Err(ScoreFailure::failed("ValueError", false, None));
    }
    let mut rng = PyRandom::from_seed_str(&format!("holdout-order:{seed}"));
    let mut first: BTreeMap<HoldoutUnit, u8> = BTreeMap::new();
    for unit in units {
        if !first.contains_key(unit) {
            let bit = rng
                .getrandbits_u32(1)
                .map_err(|_| ScoreFailure::failed("ValueError", false, None))?;
            let arm =
                u8::try_from(bit).map_err(|_| ScoreFailure::failed("ValueError", false, None))?;
            first.insert(unit.clone(), arm);
        }
    }
    let exact_holdout = metric.is_holdout();
    let mut baseline_scores = Vec::with_capacity(examples.len());
    let mut evolved_scores = Vec::with_capacity(examples.len());
    let mut baseline_exact_scores = exact_holdout.then(|| Vec::with_capacity(examples.len()));
    let mut evolved_exact_scores = exact_holdout.then(|| Vec::with_capacity(examples.len()));
    let mut first_arm = Vec::with_capacity(examples.len());
    let mut unit_ids: BTreeMap<HoldoutUnit, usize> = BTreeMap::new();
    for (index, (example, unit)) in examples.iter().zip(units).enumerate() {
        let case = index.saturating_add(1);
        let arm = first.get(unit).copied().unwrap_or(0);
        first_arm.push(arm);
        let next_unit = unit_ids.len();
        let unit_id = *unit_ids.entry(unit.clone()).or_insert(next_unit);
        let (baseline_position, evolved_position) = if arm == 0 { (1, 2) } else { (2, 1) };
        let (baseline_score, evolved_score) = if arm == 0 {
            let baseline_location = Some(HoldoutLocation::new(
                "baseline",
                case,
                baseline_position,
                "response",
            ));
            let baseline_score = score_one(
                predictor,
                baseline_body,
                example,
                metric,
                baseline_location.clone(),
            )?;
            record_score(
                &mut evidence,
                index,
                unit_id,
                0,
                true,
                &baseline_score,
                metric,
                baseline_location,
            )?;
            let evolved_location = Some(HoldoutLocation::new(
                "evolved",
                case,
                evolved_position,
                "response",
            ));
            let evolved_score = score_one(
                predictor,
                evolved_body,
                example,
                metric,
                evolved_location.clone(),
            )?;
            record_score(
                &mut evidence,
                index,
                unit_id,
                1,
                false,
                &evolved_score,
                metric,
                evolved_location,
            )?;
            (baseline_score, evolved_score)
        } else {
            let evolved_location = Some(HoldoutLocation::new(
                "evolved",
                case,
                evolved_position,
                "response",
            ));
            let evolved_score = score_one(
                predictor,
                evolved_body,
                example,
                metric,
                evolved_location.clone(),
            )?;
            record_score(
                &mut evidence,
                index,
                unit_id,
                1,
                true,
                &evolved_score,
                metric,
                evolved_location,
            )?;
            let baseline_location = Some(HoldoutLocation::new(
                "baseline",
                case,
                baseline_position,
                "response",
            ));
            let baseline_score = score_one(
                predictor,
                baseline_body,
                example,
                metric,
                baseline_location.clone(),
            )?;
            record_score(
                &mut evidence,
                index,
                unit_id,
                0,
                false,
                &baseline_score,
                metric,
                baseline_location,
            )?;
            (baseline_score, evolved_score)
        };
        if exact_holdout {
            let baseline_values = baseline_exact_scores.as_mut().ok_or_else(|| {
                ScoreFailure::failed(
                    "ValueError",
                    false,
                    Some(HoldoutLocation::new(
                        "baseline",
                        case,
                        baseline_position,
                        "grading",
                    )),
                )
            })?;
            baseline_values.push(baseline_score.value.clone());
            baseline_scores.push(baseline_score.rendered);
            let evolved_values = evolved_exact_scores.as_mut().ok_or_else(|| {
                ScoreFailure::failed(
                    "ValueError",
                    false,
                    Some(HoldoutLocation::new(
                        "evolved",
                        case,
                        evolved_position,
                        "grading",
                    )),
                )
            })?;
            evolved_values.push(evolved_score.value.clone());
            evolved_scores.push(evolved_score.rendered);
        } else {
            baseline_scores.push(baseline_score.rendered);
            evolved_scores.push(evolved_score.rendered);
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

/// Record one scored arm when evidence recording is enabled.
#[allow(clippy::too_many_arguments)]
fn record_score(
    evidence: &mut Option<&mut HoldoutRecorder>,
    example_index: usize,
    unit_id: usize,
    arm: u8,
    first: bool,
    score: &ExampleScore,
    metric: &SkillMetric,
    location: Option<HoldoutLocation>,
) -> std::result::Result<(), ScoreFailure> {
    let Some(recorder) = evidence.as_deref_mut() else {
        return Ok(());
    };
    let text = if metric.is_holdout() && !metric.is_exact() {
        score.value.to_string()
    } else {
        float_score_text(score.rendered)
    };
    let detail = score.fitness.is_none().then_some(score.feedback.as_str());
    recorder
        .record(
            example_index,
            unit_id,
            arm,
            first,
            &score.response,
            &text,
            score.fitness.as_ref(),
            detail,
        )
        .map_err(|_| ScoreFailure::failed("EvidenceError", false, location))
}

/// Execute one module call and score its output against the example rubric.
fn score_one(
    predictor: &dyn SkillPredictor,
    skill_text: &str,
    example: &EvalExample,
    metric: &SkillMetric,
    mut location: Option<HoldoutLocation>,
) -> std::result::Result<ExampleScore, ScoreFailure> {
    if let Some(at) = location.as_mut() {
        at.phase = "response";
    }
    let module = SkillModule::new(skill_text);
    let output = module
        .forward(predictor, &example.task_input)
        .map_err(|error| match &error {
            LmError::BudgetExhausted { .. } => ScoreFailure::budget(location.clone()),
            _ => ScoreFailure::failed(error.kind(), error.is_timeout(), location.clone()),
        })?;
    if output.trim().is_empty() {
        return Err(ScoreFailure::failed(
            "EvolutionError",
            false,
            location.clone(),
        ));
    }
    if let Some(at) = location.as_mut() {
        at.phase = "grading";
    }
    let gold = GoldExample::new(
        example.task_input.clone(),
        example.expected_behavior.clone(),
    );
    let prediction = Prediction::new(output.clone());
    if metric.is_holdout() {
        let (score, fitness) = metric
            .holdout_score_with_fitness(&gold, &prediction)
            .map_err(|error| gates_score_failure(&error, location.clone()))?;
        if !score.is_in_unit_interval() {
            return Err(ScoreFailure::failed("ValueError", false, location));
        }
        let rendered = score
            .to_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| ScoreFailure::failed("ValueError", false, location.clone()))?;
        let feedback = if let Some(fitness) = &fitness {
            fitness.feedback.clone()
        } else {
            let detail = SkillMetric::new(None, None, None, metric.is_exact())
                .evaluate(&gold, &prediction)
                .map_err(|error| gates_score_failure(&error, location.clone()))?;
            detail.feedback
        };
        return Ok(ExampleScore {
            value: score,
            rendered,
            fitness,
            feedback,
            response: output,
        });
    }
    let detail = metric
        .evaluate(&gold, &prediction)
        .map_err(|error| gates_score_failure(&error, location.clone()))?;
    if !detail.score.is_finite() || !(0.0..=1.0).contains(&detail.score) {
        return Err(ScoreFailure::failed("ValueError", false, location));
    }
    let value = Fraction::from_f64(detail.score)
        .map_err(|_| ScoreFailure::failed("ValueError", false, location))?;
    Ok(ExampleScore {
        value,
        rendered: detail.score,
        fitness: None,
        feedback: detail.feedback,
        response: output,
    })
}

/// Classify metric errors without exposing judge response contents.
fn gates_score_failure(error: &GatesError, location: Option<HoldoutLocation>) -> ScoreFailure {
    match error {
        GatesError::Value(_) => ScoreFailure::failed("ValueError", false, location),
        GatesError::Runtime(_) => ScoreFailure::failed("RuntimeError", false, location),
        GatesError::Timeout(_) => ScoreFailure::failed("RuntimeError", true, location),
        GatesError::BudgetExhausted(_) => ScoreFailure::budget(location),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use hermes_evolve_core::config::EvolutionConfig;
    use hermes_evolve_gates::{JudgeRequest, JudgeResult, LLMJudge, RubricJudge, ScoreValue};
    use hermes_evolve_lm::LmError;

    use super::{
        EvalExample, HoldoutLocation, HoldoutUnit, ScoreFailure, SkillMetric, SkillPredictor,
        score_pairs,
    };

    const CASE_COUNT: usize = 4;
    const FAILED_CASE: usize = 2;
    const SECRET: &str = "private-marker-7731";

    fn examples() -> Vec<EvalExample> {
        (0..CASE_COUNT)
            .map(|index| EvalExample::new(format!("holdout {index}"), "Return the sum.".to_owned()))
            .collect()
    }

    fn units() -> Vec<HoldoutUnit> {
        (0..CASE_COUNT)
            .map(|index| HoldoutUnit::Group(format!("unit-{index}")))
            .collect()
    }

    fn heuristic_holdout_metric() -> SkillMetric {
        SkillMetric::heuristic().with_holdout(true)
    }

    fn judge_holdout_metric(judge: impl RubricJudge + 'static) -> SkillMetric {
        SkillMetric::new(
            Some(LLMJudge::new(EvolutionConfig::default(), judge)),
            None,
            None,
            false,
        )
        .with_holdout(true)
    }

    /// Deterministic answer used when only one cell of the grid fails.
    struct Answering;

    impl SkillPredictor for Answering {
        fn predict(
            &self,
            skill_text: &str,
            task_input: &str,
        ) -> std::result::Result<String, LmError> {
            Ok(format!("answer {skill_text} for {task_input}"))
        }
    }

    fn is_target_case(task_input: &str, case: usize) -> bool {
        task_input
            .strip_prefix("holdout ")
            .and_then(|rest| rest.parse::<usize>().ok())
            == Some(case.saturating_sub(1))
    }

    /// Deterministic exception-style category for one response cell.
    #[derive(Clone, Copy)]
    enum Fault {
        Budget,
        Client,
        Timeout,
        Blank,
    }

    struct ResponseFault {
        arm: &'static str,
        case: usize,
        fault: Fault,
    }

    impl ResponseFault {
        fn matches(&self, skill_text: &str, task_input: &str) -> bool {
            let arm = if skill_text == "baseline skill" {
                "baseline"
            } else {
                "evolved"
            };
            arm == self.arm && is_target_case(task_input, self.case)
        }
    }

    impl SkillPredictor for ResponseFault {
        fn predict(
            &self,
            skill_text: &str,
            task_input: &str,
        ) -> std::result::Result<String, LmError> {
            if !self.matches(skill_text, task_input) {
                return Ok(format!("answer {skill_text} for {task_input}"));
            }
            match self.fault {
                Fault::Budget => Err(LmError::budget_exhausted("call limit", "task")),
                Fault::Client => Err(LmError::Client(format!("{SECRET} {task_input}"))),
                Fault::Timeout => Err(LmError::Timeout(format!("{SECRET} {task_input}"))),
                Fault::Blank => Ok("   ".to_owned()),
            }
        }
    }

    /// Deterministic exception-style category for one grading cell.
    #[derive(Clone, Copy)]
    enum GradingFault {
        Runtime,
        Timeout,
        Value,
    }

    struct GradingResponseFault {
        arm: &'static str,
        case: usize,
        fault: GradingFault,
    }

    impl RubricJudge for GradingResponseFault {
        fn evaluate(&self, request: &JudgeRequest<'_>) -> hermes_evolve_gates::Result<JudgeResult> {
            let arm = if request.agent_output.contains("baseline skill") {
                "baseline"
            } else {
                "evolved"
            };
            if arm == self.arm && is_target_case(request.task_input, self.case) {
                let input = request.task_input;
                let message = format!("{SECRET} {input}");
                return Err(match self.fault {
                    GradingFault::Runtime => hermes_evolve_gates::GatesError::Runtime(message),
                    GradingFault::Timeout => hermes_evolve_gates::GatesError::Timeout(message),
                    GradingFault::Value => hermes_evolve_gates::GatesError::Value(message),
                });
            }
            Ok(JudgeResult {
                correctness: ScoreValue::Number(1.0),
                procedure_following: ScoreValue::Number(1.0),
                conciseness: ScoreValue::Number(1.0),
                feedback: None,
            })
        }
    }

    fn first_arms() -> Vec<u8> {
        score_pairs(
            "baseline skill",
            "evolved skill",
            &examples(),
            &heuristic_holdout_metric(),
            &units(),
            0,
            &Answering,
            None,
        )
        .unwrap()
        .first_arm
    }

    fn expected_position(first: &[u8], arm_index: usize) -> usize {
        if usize::from(first[FAILED_CASE - 1]) == arm_index {
            1
        } else {
            2
        }
    }

    fn location_of(failure: &ScoreFailure) -> HoldoutLocation {
        failure.location().cloned().unwrap()
    }

    #[test]
    fn holdout_failure_attributes_arm_case_and_phase() {
        let first = first_arms();
        for (arm_index, arm) in ["baseline", "evolved"].into_iter().enumerate() {
            let response = ResponseFault {
                arm,
                case: FAILED_CASE,
                fault: Fault::Client,
            };
            let failure = score_pairs(
                "baseline skill",
                "evolved skill",
                &examples(),
                &heuristic_holdout_metric(),
                &units(),
                0,
                &response,
                None,
            )
            .unwrap_err();
            let location = location_of(&failure);
            assert_eq!(location.arm, arm);
            assert_eq!(location.case, FAILED_CASE);
            assert_eq!(location.arm_position, expected_position(&first, arm_index));
            assert_eq!(location.phase, "response");
            assert_eq!(failure.type_name(), "RuntimeError");

            let grading = GradingResponseFault {
                arm,
                case: FAILED_CASE,
                fault: GradingFault::Runtime,
            };
            let failure = score_pairs(
                "baseline skill",
                "evolved skill",
                &examples(),
                &judge_holdout_metric(grading),
                &units(),
                0,
                &Answering,
                None,
            )
            .unwrap_err();
            let location = location_of(&failure);
            assert_eq!(location.arm, arm);
            assert_eq!(location.case, FAILED_CASE);
            assert_eq!(location.arm_position, expected_position(&first, arm_index));
            assert_eq!(location.phase, "grading");
            assert_eq!(failure.type_name(), "RuntimeError");
        }
    }

    #[test]
    fn timeout_is_classified_by_error_variant_not_failure_type() {
        for timed_out in [false, true] {
            let fault = if timed_out {
                Fault::Timeout
            } else {
                Fault::Client
            };
            let failure = score_pairs(
                "baseline skill",
                "evolved skill",
                &examples(),
                &heuristic_holdout_metric(),
                &units(),
                0,
                &ResponseFault {
                    arm: "baseline",
                    case: FAILED_CASE,
                    fault,
                },
                None,
            )
            .unwrap_err();
            assert_eq!(failure.type_name(), "RuntimeError");
            assert_eq!(failure.timed_out(), timed_out);
        }
        for timed_out in [false, true] {
            let fault = if timed_out {
                GradingFault::Timeout
            } else {
                GradingFault::Runtime
            };
            let failure = score_pairs(
                "baseline skill",
                "evolved skill",
                &examples(),
                &judge_holdout_metric(GradingResponseFault {
                    arm: "baseline",
                    case: FAILED_CASE,
                    fault,
                }),
                &units(),
                0,
                &Answering,
                None,
            )
            .unwrap_err();
            assert_eq!(failure.type_name(), "RuntimeError");
            assert_eq!(failure.timed_out(), timed_out);
        }
    }

    #[test]
    fn invalid_measurements_are_attributed() {
        let first = first_arms();
        let failure = score_pairs(
            "baseline skill",
            "evolved skill",
            &examples(),
            &heuristic_holdout_metric(),
            &units(),
            0,
            &ResponseFault {
                arm: "baseline",
                case: FAILED_CASE,
                fault: Fault::Blank,
            },
            None,
        )
        .unwrap_err();
        let location = location_of(&failure);
        assert_eq!(location.case, FAILED_CASE);
        assert_eq!(location.phase, "response");
        assert_eq!(location.arm, "baseline");
        assert_eq!(location.arm_position, expected_position(&first, 0));
        assert_eq!(failure.type_name(), "EvolutionError");

        let failure = score_pairs(
            "baseline skill",
            "evolved skill",
            &examples(),
            &judge_holdout_metric(GradingResponseFault {
                arm: "baseline",
                case: FAILED_CASE,
                fault: GradingFault::Value,
            }),
            &units(),
            0,
            &Answering,
            None,
        )
        .unwrap_err();
        let location = location_of(&failure);
        assert_eq!(location.case, FAILED_CASE);
        assert_eq!(location.phase, "grading");
        assert_eq!(location.arm, "baseline");
        assert_eq!(location.arm_position, expected_position(&first, 0));
        assert_eq!(failure.type_name(), "ValueError");
    }

    #[test]
    fn budget_stop_records_the_measurement_in_progress() {
        let first = first_arms();
        let failure = score_pairs(
            "baseline skill",
            "evolved skill",
            &examples(),
            &heuristic_holdout_metric(),
            &units(),
            0,
            &ResponseFault {
                arm: "baseline",
                case: FAILED_CASE,
                fault: Fault::Budget,
            },
            None,
        )
        .unwrap_err();
        assert!(failure.is_budget());
        assert!(!failure.timed_out());
        let location = location_of(&failure);
        assert_eq!(location.case, FAILED_CASE);
        assert_eq!(location.phase, "response");
        assert_eq!(location.arm, "baseline");
        assert_eq!(location.arm_position, expected_position(&first, 0));
    }

    #[test]
    fn failure_value_carries_no_provider_message() {
        let failure = score_pairs(
            "baseline skill",
            "evolved skill",
            &examples(),
            &heuristic_holdout_metric(),
            &units(),
            0,
            &ResponseFault {
                arm: "baseline",
                case: FAILED_CASE,
                fault: Fault::Timeout,
            },
            None,
        )
        .unwrap_err();
        let value = failure.failure_value();
        assert_eq!(value["arm"], serde_json::json!("baseline"));
        assert_eq!(value["case"], serde_json::json!(FAILED_CASE));
        assert_eq!(
            value["arm_position"],
            serde_json::json!(expected_position(&first_arms(), 0))
        );
        assert_eq!(value["phase"], serde_json::json!("response"));
        assert_eq!(value["timed_out"], serde_json::json!(true));
        assert!(!value.to_string().contains(SECRET));
    }
}
